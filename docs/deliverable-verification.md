# Deliverable verification

An independent research engineer's problem is not building the thing. It is being able to say, to
someone who has no reason to trust you, exactly which of your claims are checkable and how. This
document maps the acceptance ladder this project already runs on its code onto the deliverables the
work is meant to produce.

It exists because the methodology was strong and the mapping was missing. Twenty rounds produced a
detailed engineering gate and no statement of what "verified" means for a proposal, a benchmark
figure quoted to a funder, or a published model someone else might build on.

## The rule everything else derives from

> A result labelled MEASURED that produced no network or compute activity is the most serious
> defect class in this project.

Two corollaries, both of which have caught real defects:

- **A control that renders but changes nothing is a defect** - and so is one that changes the run
  while the architecture diagram above it stays still. Round 20 found five: a QKD protocol selector
  that switched the simulation while the diagram kept saying BB84; a satellite page whose four
  channel parameters had never been rendered at all, so the eavesdrop check it advertised could not
  fire; an OptiQKD checkbox that measured a 48.8% surrogate SKR gain and showed nothing; a Workload
  selector that ran a real encrypted convolution and drew the same arrow as a dot product; and an
  Inference selector with no visible effect anywhere.

  The method that found them is worth keeping: **set each control to each value and diff the
  rendered output**, rather than reading the code and reasoning about it. Four of the five had
  correct-looking code paths. The QKD one even carried a comment claiming the fix had been made -
  the `e91` branch existed and was unreachable, because the diagram was handed the crypto-agility
  family rather than the protocol.

  A **seventh** was found in Round 21, and it is the one this rule was written for: `qrng_eps_log2`
  had been *restored* by Round 20 on the stated grounds that it "moves the extracted bit count". It
  does not, at any value the spinner can reach. It moves the leftover-hash-lemma ceiling, and the
  delivered output is min(ceiling, requested) with requested almost always the smaller - so at 1024
  bits every eps from -1 to -128 returns byte-identical output. A comment asserting the control works
  is not evidence that it does, and this one had survived a round that specifically re-examined it.
  The ceiling is now reported, which is the observable the parameter actually moves.

  Fixing it surfaced a worse defect of the same family: at 64 bits and eps -128 the run delivers ONE
  bit and reported health PASS with min-entropy 0, because both SP 800-90B continuous tests return
  "passed" when handed too little data. A check that passes because there is nothing left to test is
  the MEASURED-with-no-work rule in its purest form. INCONCLUSIVE is now a third outcome.

  A sixth was found only by repeating the sweep on a **second view of the same state**. The
  Orchestration page's graph is memoised, and its `useMemo` dependency array listed `kem`, `qkd` and
  `sig` but not `qkdProtocol` - so the wiring was correct, the label function was correct, and the
  node still never changed. Code review cannot catch that: both halves read right. Two lessons
  carried forward: **audit every view that renders the same state**, not one per page, and **read
  the rendered node text, not the DOM you expect** - the first sweep queried `svg text` and returned
  nothing at all, because that graph renders React Flow HTML nodes rather than SVG.
- **A number must be either traceable to config or produced by a measurement in this session.**
  Anything else is a literal, and gets moved into `defaults.py` or deleted.

## The ladder

Eight gates. Steps 1-3 and 5-8 are pass/fail; step 4 is a loop that runs until clean.

1. **Static** - `pytest -m "not slow"`, `scripts/export_config.py --check` parity,
   `npx tsc --noEmit`, `npm run build`.
2. **Artefact** - for anything published: the int8 graph must agree with fp32 on at least 0.99 of
   the confident set and the fp32 graph must match its source model to $`10^{-4}`$. A graph that misses the
   bar is withheld, not shipped with a relaxed gate.
3. **Environment** - `self.crossOriginIsolated === true` on the deployed page, or every timing the
   demo prints is coarsened and invalid. Zero `/api` calls in demo mode, verified in the network
   panel rather than by reading code.
4. **Content, in Chrome, every page** - four axes, iterated until clean. The executable form of this
   gate is the browser verification checklist - maintained privately, not in this repository (results recorded in `verification-log.md`, which is published): six route patterns over ten landable pages plus three negative paths (recounted 2026-08-13 against `App.tsx` and the deployed site; the previous figure disagreed with the checklist's own route table, and `/usecase/demo` - counted as a page by one round - renders "No such use case"), fourteen
   regions per use-case page, eight axes, and the numeric edges to type into every field. It is a
   file rather than a habit because what gets reconstructed from memory each round is whatever
   someone remembers to look at.
   - *Wording* matches the primary source. Never "experiment" for a simulation, never
     "information-theoretic" where it does not hold.
   - *Numbers* are config-traceable or session-measured.
   - *Controls* each produce an observable, distinct change, captured by diffing run metrics before
     and after.
   - *Provenance* is labelled, and a MEASURED label is backed by observable work.
5. **Container** - build both stacks, then re-run step 4 against the containerised build, because it
   can differ from the dev server.
6. **Live deploy** - re-run step 4 against the public URL. COOP/COEP, CDN reachability and cache
   behaviour all differ from localhost. Check the bundle hash agrees across the container, the
   public URL and `document.querySelectorAll('script[src]')` before trusting any browser result.
7. **Git-only deployment** - commit, push, then pull and build on the server. Never rsync.
8. **Final greps** - no new literals, no Japanese in public files, CI green on the head commit.

   As of Round 21 there is **no** Japanese in any tracked text file - the rule holds with no
   exceptions.

   `.gitignore` used to be the exception, carrying five Japanese-named `.docx` patterns. They were
   guarding a path that does not exist, so they are gone and `*.[dD][oO][cC][xX]` replaced them:
   strictly stronger, since it catches those files plus any future report whatever it is called.
   Case-folded by hand because gitignore matching is case-SENSITIVE on Linux - a plain `*.docx` lets
   `Report.DOCX` straight through, which `git check-ignore` confirms. Verified against all five real
   filenames and four casings.

   Run the grep over TEXT files only (`grep -I`). Every research PDF under `references/` matches the
   CJK byte ranges, the way arbitrary binary does; a scan that includes them reports twelve
   violations and not one is real. A check that cries wolf twelve times is a check nobody runs twice.

## Mapping the ladder onto deliverables

### A published model

The claim is "this model scores X on Y". Verified when:

- the corpus licence was read at its URL on a recorded date, and permits redistributing derived
  weights (`DatasetSpec.licence_checked`);
- the metric is the specific one, not the flattering aggregate, and the aggregate is printed beside
  it so the gap is visible;
- the published baseline is named with its source, and the comparison is like for like - same
  resolution, same split, same training regime. Round 20 rejected four architectures on precisely
  this ground: AlexNet, VGG16, DenseNet-121 and EfficientNet-B4 are benchmarked on BreastMNIST only
  ImageNet-pretrained, which this project dropped over redistribution terms, so their numbers cannot
  be compared with a from-scratch run;

  **SqueezeNet is declined too, and for a stronger reason - recorded 2026-08-13, having been the one
  item left open across 29 of the owner's orders.** The request was conditional: add SqueezeNet, DenseNet-121
  or AlexNet *only if they are recommended as benchmarks*. It slipped because the four-architecture
  sentence above enumerates MedMNIST+'s benchmark set, and SqueezeNet is not in it - so the item
  never matched a search for a decision that had been made about the others.

  Checked at the source rather than inherited: **MedMNIST+ (arXiv:2404.15786) evaluates ten models -
  VGG16, AlexNet, ResNet-18, DenseNet-121, EfficientNet-B4, and five ViT-B/16 variants - and
  SqueezeNet is not among them.** Two independently framed reads of the paper's HTML agree, and its
  own sentence names the convolutional set as "VGG16, AlexNet, ResNet-18, DenseNet-121, and
  EfficientNet-B4, all of which were pretrained on the ImageNet1k dataset". An internal planning
  note had recorded SqueezeNet as being in that set; it is not.

  So the four rejected architectures have a published BreastMNIST comparator this project cannot use
  (wrong training regime). SqueezeNet has **no published BreastMNIST comparator at all** - none in
  MedMNIST+, and none cited anywhere in this repository's references. Training it from scratch would
  produce a number with nothing to compare it against, which is the definition of a figure that is
  not a deliverable here. The ORDER's condition is therefore not met, and its own fallback applies:
  keep the ResNet-50 plan. **Decision: declined, no repository change.**

  Not re-verified today: whether MedMNIST v2's own baseline table contains SqueezeNet. Its abstract
  names only "2D / 3D neural networks and open-source / commercial AutoML tools" without
  enumerating them. What IS established is that no SqueezeNet BreastMNIST figure is cited anywhere
  in this project, so there is nothing here to compare against either way;
- the artefact passes gate 2 and is pinned to a commit sha, never a branch;
- a browser reproduces the offline figure on the same rows, and says so when it does not.

**A negative result is a deliverable.** ResNet-50 scoring 0.7988 against ResNet-18's 0.9147 is a
reproduction of a published finding, not a failure. So is `quantum_beats_classical: false`.

### A label on a diagram

A diagram is the most-looked-at part of a page and the least likely to be tested. Verified when
every control that alters the run alters what the diagram says, checked by diffing rendered text
across each control's values - and when a figure it shows names the model that produced it. Round 20
found `qkd_optimized_skr` printed beside `skr` where the two came from *different models*: the
optimiser's analytic surrogate against the decoy-state simulation. The pair read as the optimiser
making things worse, 0.0035 against 0.00906, while the same panel claimed +48.8%. Both ends of the
ratio are now emitted under names that say which model produced them, so the percentage is checkable
in place.

### A model that runs under encryption

Verified when the encrypted path evaluates the **published weights**, not an architecture of the
same shape, and when the run says which of the two it did. Round 20 closed this for medical: the
convolution ran on the student's shape with a stated kernel pattern until the student began
publishing a structural `weights.json` its ONNX could not supply.

Two preprocessing traps surfaced doing it, both of the same family - a missing step that produces
plausible output rather than an error:

- The exporter's first version inferred activations from layer types and dropped the ReLU between
  the conv and the pool. The result reproduced **every argmax** on the 156-image test split while
  its logits were off by $`1.5 \times 10^{-1}`$. Activations are now read from the trained module order, and an
  independent re-implementation built from the JSON alone agrees with torch to $`4.4 \times 10^{-8}`$.
- The linear students published coefficients but not the `StandardScaler` they were fit on, so
  their graphs accept raw features and answer confidently wrong. That is why they had no evaluation
  sample: generating one naively would have shipped the wrong number instead of an error.

### A benchmark figure quoted to a third party

Verified when the number is reproducible from a stated command on stated data, its baseline is
named, and its unit is what it claims. A latency that is a measured unit cost multiplied by a
modelled op count is an estimate, and must say so. Round 20 removed one: the CNN workload multiplied
a dot product's latency by about 401 and presented the result as measured; it now performs a real
encrypted convolution and reports the rotation count it actually executed.

### A protocol implementation

Verified when the construction's own constraints are checked, not merely quoted. QSMS is defined
over $`GF(d)`$ with $`d`$ prime and $`n \le d \le 2n`$; the shipped config pinned $`d = 4099`$ for $`n = 7`$, which
satisfied "prime" and "exceeds n" and nothing else, and silently disabled the exact statevector
simulation the UI described. Where two of a construction's requirements genuinely conflict - here,
the field bound against the sum not wrapping - the run records which trade it made rather than one
being imposed invisibly.

### A funding or grant claim

Every figure traces to a gate above, and every limitation the gates exposed is stated in the same
document as the claim. The asymmetry is the point: one unsupported number invalidates the reader's
trust in the supported ones, which is expensive precisely because most of them are good.

## The backlog gate

The deferred list has grown for three consecutive rounds: `results/` went 953 files to 1133,
`REFERENCES.md` provenance columns were promised in three plans before landing, and Prometheus went
from "add a dashboard" to "charts nothing" to "zero call sites".

So a round is not complete when its new work passes. It is complete when:

- every item it defers is recorded with the reason and the condition that would resolve it;
- no item has been deferred three rounds running without either being done or being reclassified as
  a decision. Round 20 reclassified two: `finance_aml.gnn` and `telecom_ids.transformer` are not
  backlog, they are documented decisions - the finance GNN is the weaker model on AMLworld and its
  FHE path is published as non-compiling, and the telecom corpus has unresolved redistribution
  terms;
- the count of deferred items did not increase.

**Round 32 failed the first and third clauses at once - three items closed, at least six opened with no
condition - and the audit that repaired it is in "Round 33" below.** Read that section before adding
anything to a deferred list here, because it is where the conditions live and where four items were
reclassified for failing `QC16`.

**Round 21 recorded two failures against this gate and then closed both, rather than carrying them
into a fourth round.** They are kept here as the evidence for why the gate exists, in the past tense
they now belong in.

`results/` had gone 953 to 1133 to 1421 files across three rounds with no retention mechanism
anywhere in the tree. It is gitignored, so this was local and VPS disk rather than repository bloat -
which is exactly why it stayed easy to defer rather than easy to notice. Closed:
`orchestration.keep_runs` (default 200, 0 disables) prunes on persist, grouped by run stem so a run
is kept or removed whole. Measured after: 600 files, 200 runs.

Prometheus had zero call sites in its third consecutive round. `monitoring/exporter.py` defined four
metrics and three recorder helpers with no caller outside that file, and `BENCH_LATENCY` had no
reader at all, not even inside it - so `/metrics` served a valid, permanently empty scrape and the
Grafana dashboard charted it. The gate's own escalation had run "add a dashboard" to "charts nothing"
to "zero call sites". Closed: the recorders are called from `orchestration/pipeline.py` per stage and
per run, and from `benchmark/runner.py` for the path label `BENCH_LATENCY` was always going to need.
Measured: the scrape goes from 1 series to 39 after one run, and `tests/test_monitoring_wired.py`
asserts that production code calls them rather than that the helpers exist.

Also closed in Round 21: the EU AI Act Art. 50 disclosure, which had become a live obligation five
days before the work started, and the liboqs version mismatch, which turned out to be worse than
recorded - the Dockerfile cloned the default branch, so two builds of the same commit of this repo
could ship different cryptography with nothing recording which. Pinned to 0.16.0.

## Decisions, so they stop being backlog

The gate says an item deferred three rounds must be done **or reclassified**. Round 22 audited the
ledger and found three that had been carried without either, plus one that silently left the list.
Reclassifying is not a way of avoiding work - it is the honest label when the answer is "no", and
these four had answers.

**WebGL: declined, and it will not be implemented.** Six of the owner's orders asked for the demo to compute
client-side "using JavaScript, WebAssembly, WebGL/WebGPU", and Round 21 explicitly scheduled this
written decline and then did not write it - so it survived six requests and one plan that named it.
The reason it was never built is that it cannot be: **ONNX Runtime Web ships WASM and WebGPU
execution providers, not a WebGL one**, and Transformers.js is the same. The instruction listed WebGL
and WebGPU as alternatives, and this project took the one that exists. WebGPU is implemented, probed
for a genuine hardware adapter, and declined when the adapter is a software rasteriser. Nothing is
missing; the list simply named a technology the runtime does not offer.
*Reopens if* ONNX Runtime Web ships a WebGL execution provider - a fact about the dependency, so it
is checked by reading that release's provider list, not by re-arguing the decision. "It will not be
implemented" is a statement about the runtime's capabilities and expires the moment they change.

**ZeroGPU Space: blocked on a date, not on work.** Four consecutive rounds, the longest-carried item
here. `spaces/qsh-inference/` exists, and `ProvenanceBadge` declares a `remote` tier no code path
sets. **BLOCKED UNTIL 2026-09-01**, a Hugging Face account-age unlock. **DEADLINE EXECUTED Round 43**
- and the discharge is that the decision was already taken and never stamped here. "ZeroGPU: DECIDED
2026-08-10, and the decision is not to wire it" is recorded further down this file; this paragraph
kept its blocker unstamped, so `tests/test_register_deadlines.py` would have gone red on 2026-09-01
on wall-clock alone, with no code change and nothing left to decide. Seventeen days of warning,
found by reading the gate rather than by waiting for it. That is a condition, not a
task, so it is recorded as one: **when the account unlocks, wire it or delete the Space and the
`remote` tier together.** It must not appear in a fifth deferred list unqualified.

Round 39 added the marker so the date is enforced rather than remembered:
`tests/test_register_deadlines.py` fails from 2026-09-01 with no code change, which is the only way
a gate can fire on an item whose defining property is that nobody is editing it. Four rounds of
"still blocked" happened because the blocker was a sentence. **Do not move the date** when it goes
red - wire the Space or delete it and the `remote` tier, then stamp this paragraph. Moving the date
is how the arXiv deadline in item 11 reached Round 39. [Discharged by the stamp above: decided against wiring it, and the `remote` tier is gone; `spaces/qsh-inference/` stays as a record.]

**OpenFHE `EvalBootstrapSetup` SIGSEGV: THE REOPEN CONDITION HAS BEEN MET. Round 55.**
Measured on this EL9 host with `QSH_REQUIRE_OPENFHE_BOOTSTRAP=1`, three consecutive runs:
**16.85 s, 16.05 s, 16.82 s, all exit 0.** The crash does not reproduce. The paragraph below
states its own reopen condition as "if the crash stops reproducing on the pinned OpenFHE
version on EL9", and nothing was watching for that - a condition with no executor, which is
the shape this round kept finding. `scripts/ci_local.sh` now runs the test as step 17, so the
condition is checked every round rather than remembered.

This also closes the gap that the script's header claimed away: ci.yml runs this test as a
blocking job and step 1 here deselects it with `-m "not slow"`, so "runs every blocking CI
gate" was false for exactly one job, and nothing compared the two step sets. The original
decision is kept below because it was right when made and the failure mode is host-specific -
if EL9 starts segfaulting again, step 17 names which platform changed.

**OpenFHE `EvalBootstrapSetup` SIGSEGV: permanently worked around, on purpose.** Three rounds. The
segfault is inside OpenFHE on AlmaLinux 9.7, and `fhe/backends.py` guards an `ImportError`, which a
segfault is not. `make test` deselects it with `-m "not slow"`; `make test-all` still dies. Fixing an
upstream crash on one host distribution is not this project's work, and the workaround is the
outcome rather than a placeholder for one. Recorded as a decision.
*Reopens if* the crash stops reproducing on the pinned OpenFHE version on EL9 - which CI already has
standing evidence about, since the workflow runs that one deselected test on purpose with
`QSH_REQUIRE_OPENFHE_BOOTSTRAP=1` on ubuntu-24.04. Two platforms, one of which passes, is the whole
reason this is a host-specific workaround rather than a missing feature; if the EL9 host starts
passing, the deselection is dead weight and `make test-all` should stop dying.

**node-seal is on SEAL 4.1.2, and node-seal is the constraint, not us.** Promised in Round 19,
tasked again in Round 21, never written, and then it dropped off the list without resolution. The
answer: `web/package.json` pins `node-seal ^7.0.0`, 7.0.0 is installed, and node-seal 7.0.0's own
package metadata states SEAL 4.1.2. **Re-checked 2026-08-09** - node-seal 7.0.0 (2025-11-08) is
still the newest node-seal on npm, so this is not a stale pin here.

The wording this file carried until Round 23 - "and that is upstream's newest" - was ambiguous in a
way that flattered the position. It is true of node-seal and false of SEAL. Measured: Microsoft SEAL
has shipped **six releases since 4.1.2** and reached **4.4.3 on 2026-08-04**.

**Round 32 correction, and it was wrong in the direction that matters.** Until now this paragraph said
4.4.0 was "described only as 'Major security update', with no further detail". That is true of the
GitHub *release body* and false of the changelog. `CHANGES.md` on `main`, read at the primary source
2026-08-11, gives six bullets and the first is stronger than "Major":

> **Critical security update:** all users should upgrade to Microsoft SEAL 4.4.0 as soon as possible.
> Hardened untrusted deserialization. Restored loading of objects serialized by earlier Microsoft SEAL
> 4.x minor releases; the wire format is unchanged. Fixed native memory-safety and concurrency defects
> across ciphertext evaluation and memory management. Hardened the C ABI and .NET wrapper against
> various failures. Strengthened cryptographic input validation and release-build/dependency security
> controls.

So this register **under-stated a critical advisory in a dependency the browser demo ships**, which is
the worse direction to be wrong in, and it did so while `report/technical-report.tex` described it
correctly - the one place that had it right was the one an audit flagged as overclaiming. The lesson is
narrow and practical: **a GitHub release body is not a changelog.** Read `CHANGES.md`.

The correction also sharpens the WASM question rather than leaving it open. 4.4.1 fixes a MinGW build
and 4.4.3 fixes null-output-pointer dereferences and C++ exceptions leaking across the **C API**
boundary (issues #753-#755) - and the hedge "whether C API fixes reach an Emscripten/WASM build is
unverified" is correct for those. But **untrusted deserialization and ciphertext-evaluation memory
safety are core C++**, not the C API, so 4.4.0's two most serious items **do** reach a WASM build. The
hedge applies to 4.4.3, not to 4.4.0, and applying it to both was how the more serious release came to
read as the less consequential one.

What this does and does not mean for the demo is in `docs/threat-model.md`: `clientFHE.ts` deserialises
only ciphertexts it produced in the same tab, so the hostile-input precondition for the deserialization
hardening is absent here. Round 19's instruction was to document the gap rather than claim a
vulnerability, and that still holds - a GitHub Security Advisory query for SEAL returns **no
advisories** and no CVE exists. The version and release history are recorded as facts, the gap is
recorded as widening, and no vulnerability is claimed.

**Re-check this on any round that touches the FHE path.** Round 31 touched `requirements-fhe.txt` and
did not honour that trigger, which is how a three-week-old critical advisory went unread; the cadence
since April 2026 is roughly monthly.

### Is a bump available? Measured in Round 32, and the answer is yes

Round 31 declined FIDESlib on a build outcome rather than a README claim. The same method applied here,
because "node-seal is the constraint" had been asserted for several rounds without anyone trying it.

What node-seal actually is: `.gitmodules` points `submodules/SEAL` at **`s0l0ist/SEAL`**, a fork with
zero tags and one branch, pinned at commit `dd3c6548`. Diffed against `microsoft/SEAL` v4.1.2, the fork's
divergence is **purely additive** - `native/src/seal/bindings.cpp` (1,005 lines of Emscripten embind),
`base64.h`, CMake glue, and bumped bundled ZLIB/Zstd. **It modifies no SEAL crypto source.**

So the test was: take `microsoft/SEAL` v4.4.3, add the fork's binding layer, build to WASM.

| step | result |
|---|---|
| configure (emcmake, mirroring node-seal's own `seal-cmake.sh`) | exit 0 |
| build (emmake, emcc 6.0.6) | exit 0, **0 errors** |
| `bindings.cpp` object | `build_final/.../bindings.cpp.o` produced |
| library | `libseal-4.4.a`, 4.9 MB |

**The embind layer compiles unchanged against SEAL 4.4.3's public API.** That is the question that
mattered, and it is answered.

**The one blocker found is not SEAL's, and it is a build flag.** The first attempts died on
`native/src/seal/util/defines.h:84: error: "Unsupported system"`. That guard tests for the bare
`EMSCRIPTEN` macro, and it is **byte-identical in 4.1.2 and 4.4.3** - so this is not a regression. The
cause is upstream Emscripten: emcc 6.0.6 defines `__EMSCRIPTEN__` and **not** bare `EMSCRIPTEN` (verified
with `emcc -dM -E`). Passing `-DEMSCRIPTEN` fixes it. Two consequences worth separating:

- A node-seal bump to 4.4.3 is a **build-configuration change plus a submodule re-point**, not a porting
  exercise.
- node-seal's own build would fail the same way on a current emsdk **at 4.1.2**, because it does not pass
  that define and relies on a deprecated macro. Its nine months without a release is not only a
  maintenance signal; the build is pinned to an emsdk era.

**What was NOT verified, so it is not claimed:** a CKKS encrypt/evaluate/decrypt round trip through the
linked WASM module. This built the static library and the bindings object; it did not produce and exercise
the full `node-seal` JS package. That is the remaining step before any bump ships, and it is the step that
would catch a behavioural difference the compiler cannot see.

Reopening condition, now concrete rather than "wait for node-seal": either upstream node-seal cuts a
release on SEAL 4.4.x, or this project carries the three-line delta (fork re-point, `-DEMSCRIPTEN`,
rebuild) and passes a round-trip test. The second is now known to be reachable.

**Genomics has no label, so it has no QCNN: declined, and not for the reason recorded for two
rounds.** The deferral condition on file was the per-score licence audit. Round 31 checked what would
actually happen if that audit came back clean, and the answer is nothing: `scripts/train/qcnn_variational.py`
is supervised end to end - a labelled loss (`BCEWithLogitsLoss` on two classes, `CrossEntropyLoss`
on more), best epoch chosen on a validation split, and a report block comparing against whichever
baseline the regime warrants (`all_positive_f1`, `majority_baseline`, or the macro-F1 floors) - and
**1000 Genomes is a reference panel with no breast-cancer case/control status**. `registry.py` already says so, and
`genomics_prs.py` records `auroc=null` rather than inventing one. There is no `y` to train against.

Two ways to manufacture one, both rejected on their merits rather than on effort:

- **Regress the PRS itself.** The target would be a weighted dot product of the input dosages, which
  is precisely what the CKKS path already computes exactly. The classical logistic-regression
  baseline in the same script would win by construction, and would be right to. Fitting a
  variational circuit to reproduce a linear function of its own inputs measures nothing.
- **Dichotomise at the high-risk cut.** That derives the label from the model's own output, so the
  circuit would be scored on agreeing with the thing it was given. It also inherits the finding this
  use case exists to show - that one globally-set cut flags a far larger share of AFR than EUR - and
  would relabel a known ancestry artefact as ground truth.

So the honest scope is: finance and medical have trained QCNN weights because they have labelled
corpora; genomics does not and will not until a labelled cohort with usable terms exists, which is a
data-access question and not a modelling one. That is a stronger trigger than the licence audit,
because a licence to redistribute a reference panel still would not put a phenotype in it.
`tests/test_qcnn_usecases.py` continues to compare the availability set against the files on disk in
both directions, so if weights ever do appear the claim cannot go unnoticed.

**WS4(f), hiding the circuit from the client: not claimable on this machinery.** Moved here from the
deferred list, because it is not a backlog item - it is in tension with the mechanism. Under plain
QOTP the client decrypts by applying the circuit's action to its own Pauli frame, so "the client
updates its frame" and "the client does not learn the circuit" are close to mutually exclusive.
`qcnn.py` emits `hides_circuit_from_client: False` and `tests/test_qhe_fhe.py` asserts it is False, so
claim, artifact and test agree. Earning it would mean implementing the Ortega and Martin-Delgado
construction, which this repository does not. WS4(c) is met for Clifford circuits and is claimed
separately, so (f) no longer rides along with it. See also "What this project cannot verify".

**Rust and tfhe-rs in the client: DECLINED, and it should have been recorded three rounds ago.** Asked
for explicitly in one of the owner's orders ("if tfhe-rs is implementable on WebGPU, introduce it; Rust is
acceptable as well as JavaScript for client-side processing") and then listed among the required
client-side technologies in two more. It was never done and never declined - the repository has no
`Cargo.toml`, `tfhe-rs` appears only in licence tables, and the private checklist contained the
whole-word `rust` **zero** times in 2,748 lines. That is the "items that vanish without a decision"
failure this gate exists to catch, and it is worse than a stale deferral because there was nothing on
any list to go stale.

Two independent reasons, either sufficient:

- **It cannot do the thing it would be adopted for.** Zama's own TFHE-rs WASM documentation states the
  build supports key generation, encryption and decryption but **not FHE computation**, and IACR ePrint
  2026/515 defines "client-side operations" the same way while the server evaluates. Adopting Rust to
  get in-browser FHE evaluation would produce a client that encrypts and decrypts - which is what the
  demo's PQC path already does in TypeScript, and less than what its CKKS path already does through
  `node-seal`. There is no capability to gain.
- **The licence reason this project had recorded was imprecise, and the accurate one is sharper.**
  `references/REFERENCES.md` said "the commercial terms for the tfhe-rs family require a paid licence".
  Read at the primary source, tfhe-rs is **BSD 3-Clause Clear**, whose distinguishing clause is "NO
  EXPRESS OR IMPLIED LICENSES TO ANY PARTY'S PATENT RIGHTS ARE GRANTED BY THIS LICENSE". The copyright
  grant is permissive; the **patent grant is expressly withheld**. That is a stronger objection for a
  project whose rule is commercial-OK dependencies, and it is checkable in one file rather than being a
  claim about a vendor's pricing.

So Rust is not missing from the client-side stack, it is declined, and WASM is present without it -
`node-seal` (SEAL through Emscripten) and `emp-wasm` are both WebAssembly. The condition that would
reopen this: Zama shipping FHE **evaluation** in the WASM target, or any Rust FHE library doing so under
a licence that grants patent rights.

### Additional models: DECIDED, re-stated 2026-12-02 (Round 86) - none further needed today

**Re-stated 2026-12-02.** Since the statement of 2026-11-08, nine registry models were added, each to serve a page or a
pre-registered question rather than to chase a trigger below, by the day `models/metrics.json` first names it:
`finance_aml.mlp_large` (2026-11-10) and `finance_aml.gnn_compact` (11-12), which run under CKKS and garbled circuits;
`medical_fl.cxr_fedavg` (11-14); IBM's `finance_aml.gnn` (11-16) and `finance_aml.gnn_causal` (11-18);
`medical_fl.square_student` (11-19) and `medical_fl.nodule3d_square_student` (11-25), whole under CKKS;
`telecom_ids.nidd_federated` (11-26); and `medical_fl.encoder_square_head` (11-30). Two site-file networks, which the
registry does not hold, replaced linear students: F7b's square network on finance (2026-11-25) and the 5G-NIDD square
network on telecom (2026-11-28; `web/src/lib/pageEncryptedModels.ts`). The sixth trigger below is met (2026-11-30).
The binding constraint is unchanged, and no further model is needed today; the model decisions left open are the
owner's (Multi-GIN+EU's export, the GPL-3.0 bank set, medical extensions 4 to 6, the PNA paper-split run).
*Re-stated 2026-11-08:* `telecom_ids.nidd` (Round 49) and `satellite_comms.student` (Round 86) had been added after the
Round 43 statement; the medical CNN's MPC path, the owner's request of 2026-11-07, reuses the published student.

**Moved here from `docs/browser-verification-checklist.md` in Round 34, and the move is the point.**
That file is deliberately untracked and gitignored, so a deferred item whose resolving condition was
"add a sixth row to the trigger table" could not be verified from the repository at all. A condition
that lives outside the artifact it gates is decoration, by this project's own `QC16` test. Worse, the
`medical_fl.student.baseline_gap_note` in `models/metrics.json` asserted that a latent-encoder trigger
had been "recorded as a falsifiable trigger in the additional-model decision" when the table had five
rows and none concerned latent-space encoding - a claim appealing to a record that did not contain it,
made MORE specific in Round 33 and then filed by Round 33 as a defect against itself. The decision now
lives in a tracked file, so the appeal is checkable and the sixth trigger below is real.

Not an HF download, not fine-tuning, not transfer learning, not RL, not training something different
from scratch. The binding constraint is cryptographic rather than statistical: CKKS at ring degree
8192 gives 4096 slots and one multiplicative level per ciphertext-plaintext dot product, and anything
deeper bootstraps or switches scheme. The 2026 literature holds the model class fixed and moves the
protocol, which is the same choice this makes.

`AM1` in the checklist requires this to be re-stated with its date every round. It read "2026-08-11
(Round 31)" through Rounds 32 and 33 - two rounds during which a decision taken once read as current
because nothing made the staleness visible. Keeping it in a tracked file is what lets a reviewer see
the date go stale.

**The six triggers that would flip it**, each with the measurement that currently blocks it:

| trigger | current state |
|---|---|
| A bootstrapped CKKS CNN cheap enough for WASM at N about 8192 | cheapest bootstrapped ImageNet CNN is $`N = 2^{15}`$ |
| A real, labelled, commercial-OK QKD attack corpus | closest is QF-LOG: synthetic, four classes, subscription-gated |
| A fidelity quantum kernel beating a random forest at 8 qubits or fewer | **NO LONGER BLOCKED - Round 55.** The blocker read "concentration bound says >= 15 qubits"; arXiv:2605.31449 says 15 is where the fidelity kernel FAILS and that concentration worsens with qubit count, so 8 qubits is the favourable regime. Measured 2026-10-30 on finance and medical (pre-registered, five seeds): no quantum kernel, GP or QELM/QRC beats a tuned RBF-SVM, so **declined there** ("Round 86, 2026-11-08" below); telecom's kernel lost to its forest (`references/model-choice-vs-2026-practice.md`) |
| An encrypted transformer or tabular foundation model on any finance tabular benchmark | none published |
| Anyone publishing an encrypted BreastMNIST result above this project's | two exist, both simpler architectures |
| **A latent-space encoder whose latent fits 4096 CKKS slots at multiplicative depth 1 AND runs under `onnxruntime-web`** | Kim et al. (arXiv:2506.15258) encode chest X-rays with a VQGAN latent at downsampling factor 8, but $`f = 8`$ on this project's $`28 \times 28`$ gives $`3.5 \times 3.5`$, so the transfer is the open measurement rather than a citation. Added Round 34. **MET 2026-11-30**, pre-registered (`docs/measurements/medical-encoder-head-second-2026-11-30.json`): a client encoder distilled from the teacher's features runs under `onnxruntime-web` and its latent fits the slots; with the teacher's classifier as a linear head (depth 1, arm R1a) and with a square head (R1b) both met every criterion on the 104 judging images, and R1b, chosen by the pre-registered rule, is published as `medical_fl.encoder_square_head`. Within BreastMNIST only: at BrEaST-Lesions-USG, a site it never saw, it scores 0.514 against the control's 0.629 |

The sixth is the one `metrics.json` was already claiming existed. It is now here, with the condition
stated as a measurement someone could take rather than as a direction someone could agree with.

## Round 28: a claim retracted, and the work it would take to earn it back

**SUPERSEDED IN PART BY ROUND 30, marked in Round 33, and this is the one place in the project where the
DOCUMENTATION was weaker than the IMPLEMENTATION.** Everywhere else the risk here runs the other way, so
an unmarked supersession in this direction is worth naming rather than quietly editing. Round 30 earned
**WS4(c) back for Clifford circuits** and `README.md` has claimed it since; the retraction below, and
the standing prohibition at the end of this section, were left unmarked for three rounds. A reader
checking whether this project may cite `qotp.py` for circuit privacy therefore found a rule forbidding
exactly what the README already does, and the rule looked current because nothing said otherwise.

**Current status, so it is not reconstructed from the history below.** WS4(c) is **MET for Clifford
circuits**: a random Clifford word over {H, S, CNOT} is evaluated on the QOTP-encrypted state, the
client tracks the Pauli frame through the same word, and the plaintext result is recovered at fidelity
1.0, verified at depths 8, 12, 20 and 30, one seed each (`tests/test_qhe_fhe.py`; this said "to depth
30 across seeds" until 2026-10-30) - `qhe/qcnn.py::qotp_clifford_random_circuit_demo`, with the frame
rules in `qhe/qotp.py::update_key_h/s/cnot`. WS4(f) remains **NOT met**, and is a decision rather than a
backlog item, because it is in tension with the mechanism instead of merely unimplemented - see the
bullet in "What this project cannot verify". The Round 28 text is kept in full below, because it is the
evidence for why the claim was retracted in the first place and for what the tautology looked like.

**Circuit privacy (WS4 items c and f) is NOT demonstrated, and the function that was cited for it
applies no circuit.** `qhe/qotp.py` carried `pauli_concealment_demo`, whose docstring said it
returned "fidelities proving the result (and hence the server's circuit effect) is hidden".
Reading the six lines of the body: `server_out = encrypt(psi, a, b)`. That is the INPUT state
under a mask. No gate, no unitary, therefore no circuit effect to conceal. `README.md` cited it as
the WS4(c)/(f) evidence and a passing test asserted the verdict, so the claim had three
independent-looking supports and no measurement underneath any of them.

The second half is worse than the first. `fidelity_correct_key` compared `decrypt(encrypt(psi, a,
b), a, b)` against `psi`, which is 1.0 for every input and every key by construction - and it was
half of the `circuit_private` predicate, so half the verdict was carried by a term that could not
fail. `tests/test_round2.py` asserted both the 1.0 and the verdict. This is the same tautology
this project found in `qhe/private_inference.py`, where `plain_probability` was set to the same
value it was compared against; that one was fixed in Round 25 and this was the last instance.
**When a tautology is found in one place, the remaining instances are not hypothetical - they
should be searched for by shape rather than waited for.**

What is retracted: the function is renamed `pauli_output_concealment_demo`, the tautological term
is excluded from the verdict and renamed `roundtrip_fidelity_selfcheck`, the payload carries
`applies_a_circuit: False`, and the README row now says PARTIAL and names what is missing. QOTP
input hiding is untouched and remains real.

**The condition for earning the claim back**, recorded so this does not become an item that stops
being mentioned: apply an actual circuit on the server side and propagate the Pauli frame through
it. That is well defined for **Clifford** circuits, where a Pauli conjugated by a Clifford is a
Pauli, so the client can update its frame and decrypt exactly. It breaks at **T**, since `T X
T-dagger` is not Pauli - which is precisely the difficulty Ortega and Martin-Delgado's scheme
addresses and which this repository does not implement. A Clifford-only demonstration would be
honest and worth having; until it exists, no document here may cite `qotp.py` as evidence of
circuit privacy.

**That prohibition was SATISFIED, not broken, and it is lifted for the Clifford case as of Round 30.**
The Clifford-only demonstration this paragraph asked for is what Round 30 built, so `README.md` row (c)
citing `qhe/qotp.py::update_key_h/s/cnot` alongside `qhe/qcnn.py::qotp_clifford_random_circuit_demo` is
the permitted case and not a violation. The prohibition **stands unchanged for anything containing T**,
for the reason this paragraph already gives: `T X T-dagger` is not Pauli, the frame does not propagate,
and no document here may cite `qotp.py` as evidence of circuit privacy for a non-Clifford circuit. It
was left unmarked for three rounds - Round 33 marked it.

**Two adjacent labels corrected at the same time**, both of the same kind - a true statement about
one artefact applied to a different one. `README.md` and `docs/architecture.md` called
`qhe/qcnn.py` a "Clifford+T QCNN"; that module contains no T gate at all (`AngleEmbedding` then
CNOT/RY/RZ) and its `t_count()` is a labelled Solovay-Kitaev estimate of a fault-tolerant
deployment's cost. The label is accurate for the BROWSER circuit in `web/src/lib/quantumSim.ts`,
which is built from H, CNOT and T and counts 56 of them. And `README.md` published `1.0` and
`1.2769` for what read as one ct/pt ratio; they measure qubits and bytes respectively, and the
note now says so where the number appears.

**A genomics control that announced a result it did not produce.** Selecting `Inference = QCNN` on
the genomics page rendered "the class this page surfaces comes from the quantum circuit" while no
trained weights ship for genomics, so CKKS had produced it. Two panels read the control value
instead of `artifacts.primary_inference.backend`. Fixed, and the option is now hidden where no
weights exist, since this project's rule is that such a control is removed or made real.
**Genomics QCNN training was deferred with a condition**: revisit alongside the per-score licence
audit that already blocks `genomics.prs` publication, because both turn on the same corpus
questions. `tests/test_qcnn_usecases.py` compares the availability set against the files on disk
in both directions, so the deferral cannot quietly become a stale list.

**Round 31 reclassified it, because that condition was not the binding one.** See "Genomics has no
label, so it has no QCNN" below: the licence audit could be satisfied in full and the item still
could not proceed.

## Round 29: an ignored file is not a protected file, and a staged score

**A round's worth of edits to the verification checklist was lost, and the commit message
describing them was already in the repository.** Round 28 untracked
`docs/browser-verification-checklist.md` and gitignored it, then continued editing it: a
round-trip section, four run-sheet index rows, four QCNN rows, nine consolidated duplicates and
two legend fixes. Because the file was already untracked, none of that was committed - while the
commit message for that work describes it as done. The generated report macros are the only
surviving evidence it existed (191 rows, 2,522 lines, against the 175 and 2,443 of the last
tracked copy).

The mechanism, reproduced rather than guessed: `main` at `2f0d550` still TRACKED the file, so `git
checkout main` restored the tracked copy over the ignored working one, and `git pull` past
`9d35501` - the merge that untracked it - then deleted the result. **Ignoring a file protects it
from being committed, not from being overwritten.** Any branch switch through a commit where it
was still tracked will clobber it.

Recovered to the last tracked state and the structural edits redone. A copy now lives outside the
repository and `.gitignore` carries the hazard beside the rule that caused it. The nine duplicate
consolidations were the part not yet redone at the time this was written.

**They were done in Round 30** (commit `dd9c9b0`), and the re-audit found **twelve** pairs rather than
nine. This paragraph went on asserting them as outstanding, with the superseded count, for two rounds -
which is the defect this same file diagnoses elsewhere as "a register of open items needs the same
staleness check as any other document". Round 31 found the mirror image of this in the checklist, where
a paragraph claimed a consolidation that had **not** happened, and did not check the ledger for the
inverse. Both directions are the same failure: a status line that nobody re-reads because it reads as
settled.

**Two commit messages have now described checklist work that was not in the commit.** That is the
same class as a stale document asserting a fixed item is open: the artefact and the description of
the artefact drift apart, and the description is the thing people read.

**PGS000004 / PRS313 was staged, not switched - and this paragraph went on saying so for two rounds
after it stopped being true (corrected in Round 33).** What it said, in the present tense: the
313-variant instrument and its position-keyed loader path were in place while "both the Python pipeline
and the browser still score PGS000001 / PRS77", and the switch was being taken in one step because a use
case scoring PRS313 in Python while displaying PRS77 in the browser "would be worse than either alone".

**The switch completed in Round 31 for four surfaces and in Round 32 for the fifth.** PGS000004 /
PRS313 is ACTIVE for the pipeline, the browser payload, the trainer, the registry and the generated
payload; the score in force is the config field `DataConfig.genomics_prs_score` rather than a default
written into any call site, and `tests/test_prs_pipeline_parity.py` runs the use case and compares its
output against the payload the registry points at. PGS000001 / PRS77 is RETIRED and kept only because
its dosage file is the one small enough to commit in full, so it is what CI exercises for the
rsID-keyed code path.

**Two things are worth keeping about how this paragraph aged, because they are different failures.**
For one round the shipped state was the exact INVERSE of the warning - PRS313 in the browser, PRS77 in
Python - and the sentence arguing against that split was still sitting here while the split was live.
Then Round 32 fixed this same sentence in `src/qsh/data/loaders.py`, wrote a comment block recording
that it had been wrong, and did not check whether any other copy existed. **A correction that knows it
is correcting a sentence should grep for that sentence**, which is the cheapest possible check and was
not run. That is the third instance in this file of a stale open-items entry, after the two in "CLOSED
in Round 29" and the consolidation count in Round 29 itself.

What the migration required, because it is the interesting part: PGS000004 publishes **no rsIDs at
all** - every one of its 313 harmonised rows has an empty `hm_rsID` with
`hm_source=Author-reported`. Reverse-mapping was measured on 40 positions against Ensembl GRCh37
before any code was written: 70% carry exactly one rsID, 28% carry several, allele matching
resolves about half of those, and roughly 15% would have had to be guessed - which scores a
different variant's genotypes while every number still looks plausible. Keying on `chr:pos` with
an allele match against the phase-3 VCF matched **313 of 313, none unmatched**, indels included.
The remaining steps, so they are not rediscovered: a gnomAD allele-frequency fetch by coordinate
for the ancestry overlay, a regenerated browser payload, and a `MetricSpec` change from C-index
0.628 (PPM017270) to **AUROC 0.633 [0.624, 0.641]** (PPM001647) - the latter measured on 400,812
Europeans **with covariates** (family history, genotyping array) that this repository's bare dot
product does not have, and with **8% of variants missing** in that cohort. It is a citation, not a
like-for-like target, and must be recorded as one.

The licence posture does not change: PGS000004 carries the same EMBL-EBI default terms as
PGS000001, so the migration neither unblocks nor further blocks publication, and `hf_repo` stays
None.

## Round 30: a licence condition only Hugging Face could fix, and a claim the project hid from itself

**The Hub was serving a retracted attribution and no local change could reach it.** The corrected
OPS-SAT citation had been in the tree and the baked config for two rounds. The browser fetches
each model's `eval_sample.json` from the Hub at its pinned revision and interpolates that file's
own `provenance` into the run log, so the live satellite page printed both attributions at once -
Ruszczak three times from the baked config, "Kotowski et al" once from the Hub. OPS-SAT-AD is CC
BY 4.0, so that was a licence condition being breached in public. All ten repos re-uploaded and
re-pinned; verified at each new revision by fetching the Hub rather than trusting the push log.

The lesson generalises past this incident: **the repository had corrected itself everywhere it
could see, and the surface it could not see was the one still wrong.** `HF6` checked for files on
the Hub absent locally and nothing checked the reverse. `HF7`-`HF9` now do, including the specific
case that a provenance string the browser fetches must be verified on the Hub rather than in the
repo.

**WS4(c) was already met, and the project had been carrying it as unmet.** `qcnn.py` contained a
working, tested Clifford homomorphic evaluation - real circuit on the encrypted state, Pauli frame
propagated, fidelity 1.0, maximally-mixed ciphertext - cited in no README and no doc. After
several rounds of finding overclaims this is the inverse, and it is worth noticing that the same
process produces both: nobody had read that module against the WS4 table.

The honest gap was narrow: one fixed circuit is not arbitrary circuits. Closing it needed the S
frame rule, verified numerically over 40 random states before use because a sign error is
invisible in a single fixed circuit, and a CNOT applier not hardcoded to wires 0 and 1. The demo
now draws random Clifford words and recovers the result at fidelity 1.0 to depth 30. **WS4(f) is
split out and NOT claimed** - the client must know the circuit to update its frame, so "the client
updates its frame" and "the client does not learn the circuit" are close to mutually exclusive
under plain QOTP. One row covering both could only ever read PARTIAL, which is how a met claim
stayed invisible.

**The novelty claim was restated after applying M4 to it.** Browser MPC has prior art: webSPDZ
(IACR 2025/487) compiles MP-SPDZ to WASM and names JIFF and MPyC-Web. Browser CKKS *evaluation* is
where the search came back empty - IACR 2026/515 defines "client-side operations" as
encrypt/decrypt while users "offload large computations to servers", and Zama's TFHE-rs WASM API
documents that it does not evaluate in the browser. The claim is now the composition, stated
identically in the landing page, the value page, README and the technical report, with both halves
of the asymmetry and the two caveats that travel with it: the MPC parties are notional, and the
quantum channel is simulated.

**My own Round 29 fix was half a fix, found by verifying the deploy rather than the code.** The
satellite decoy figure moved from 7.26 to 2.89 when it should have moved to 124.77: the channel
MODEL switched to free-space and the parameters fed to it still read the fibre page's keys. The
intermediate value was LOWER than the wrong original, because free-space at 50 km is less lossy
than 50 km of fibre - so a half-corrected number looked more conservative than an uncorrected one.
**A number that moves is easy to accept as fixed.** Verified this time by computing all three
values from the same model and matching the live page against them.

**The checklist could not verify the architecture the demo is built on.** No row asserted that
anything runs client-side - every check verified what was displayed, never where it ran.
`CS1`-`CS9` close that, and `AM1`-`AM3` turn "no additional model" into a dated decision with its
five falsifiable triggers rather than inertia. Telecom's overlay moves from "not implemented" to
CLOSED as impossible.

## Round 31: four deferred items closed, and two lessons about how they hid

**The backlog gate was being violated and the ledger said so.** Telecom's RandomForest attribution had
been deferred for FOUR rounds against a gate that allows three. `check:pqc` was recorded here as "a gap
rather than a decision" for the same span. Both are done. Genomics QCNN and WS4(f) are reclassified as
decisions with their real reasons. That is the deferred list shrinking by four rather than growing,
which is what the gate exists to force.

**Lesson one: a check row can ratify the thing it should catch.** The row covering telecom's
attribution read "the published model has no attribution, and the panel must say so and why". A
verifier working it confirmed the absence and PASSED. Four rounds of conscientious verification could
not have surfaced this, because the instrument had been written to agree with the defect. The same
shape appeared twice more this round: the checklist's XAI paragraph asserted for five use cases what is
true of three, so it could not catch the panel making the identical error; and the index paragraph
claimed a consolidation that had not happened, which is the hardest kind of duplicate to find because
it tells the next reader the work is done.

Worth generalising: **when an item survives several rounds of a working process, suspect the process
before the effort.** The question to ask of a long-deferred item is not "why has nobody done this" but
"what is telling everybody it is fine".

**Lesson two: the deferral's stated condition may not be the binding one.** Genomics QCNN was recorded
as blocked on a per-score licence audit. Checking what would happen if that audit came back clean:
nothing. `qcnn_variational.py` is supervised end to end and 1000 Genomes is a reference panel with no
phenotype, so there is no `y`. A licence to redistribute a reference panel still would not put a label
in it. `QC16` now asks this of every deferral - if satisfying the stated condition tomorrow would leave
the item blocked, the condition is decoration.

**Three defects found by walking the deployed site rather than reading the code**, which is the reason
that step is in the round trip:

- The genomics baseline had nowhere to render. The `MetricSpec` rename to `auroc_eur` was correct, and
  no achieved record emits that key because no AUROC is computable from a reference panel - so the
  published 0.633 appeared only inside a provenance paragraph. The number a visitor is most likely to
  quote was the hardest one on the page to find.
- Satellite's anomaly verdict and its whole attribution panel were unreachable. Both sat inside
  `if (!abort)`, and QSDC essentially never delivers: measured secrecy capacity is -51.58 bit/carrier at
  the default 800 km and still -2.15 at 200 km, the shortest downlink the panel offers. The page
  advertised a published model whose output no user action could produce.
- The genomics 2D overlay still described "the 77 variants of PGS000001, 64 resolved" after the page had
  moved to PGS000004. A stale overlay renders perfectly.

**And one found by retraining.** `generate()` returns label names and says so; the telecom trainer
unpacked them as `feature_names` and wrote them into `feature_spec.json` as `"features"`, so the
published spec advertised eight features named after the eight attack classes for a seven-feature model.
The committed JSON had been corrected BY HAND while the generator kept emitting the wrong value, under a
note reading "Generated from the source, not written by hand" - so the first retrain reintroduced it.
A hand-patched generated artifact is a defect with a timer on it.

## Round 32: a switch that reached four of five surfaces, and a gate that passed on nothing

**Three of the four most serious findings were defects the previous round introduced or left**, which is
the useful thing about this round rather than an embarrassment to bury. Round 31 closed four long-deferred
items and, in doing so, created two new ones and left a third unfinished. The lesson is not "be more
careful"; it is that **the work of closing an item is where the next defect gets made**, so a round's own
changes deserve the audit it gives everything else.

**1. The PRS313 switch reached four surfaces and missed the fifth.** The E2E pipeline read
`config.get("prs", "breast_cancer")` with nothing anywhere setting that key, so Python scored 77
rsID-keyed variants while the browser, trainer, registry and payload scored 313 position-keyed ones. And
`data/loaders.py` carried a sentence arguing that this exact split "would be worse than either alone" -
by then describing the shipped state rather than warning against it. `config.get(key, literal)` cannot
fail: an absent key silently yields the default and the result is complete and plausible. **Third
occurrence of that shape** here, after `config.usecase` read but never emitted and the free-space channel
reading the fibre page's distance keys. The common factor every time is a default no mechanism compares
against anything, so the score is now a config FIELD and `tests/test_prs_pipeline_parity.py` runs the use
case and compares its output to the payload the registry points at.

**2. The newly-gated `check:pqc` exited 0 on an empty vector file.** It asserted `accepted === 0` and
never asserted how many keys it had tested, so testing nothing reported exactly what testing 2,595 and
finding no acceptances reports. **Vendoring introduced this**: a fetch either returns the file or fails,
but a file on disk can be present and empty. It is the project's own SP 800-90B lesson - a health test
reporting PASS because it was handed too little data to fail - inside the check promoted to a gate one
round earlier. The three re-validations recorded at the time were the failure modes of the design being
replaced. Generalised as `RI9`: **after promoting any check to a gate, break it on purpose.**

**3. A citation to an authority that did not contain it.** Three source files cited "DATA_LICENSES
section 4 justifies about 30,800 genotype cells"; section 4 stated a shape and made no cell-budget
argument at all. The code invented the authority it appealed to, and the appeal reads exactly like a
checked one. Section 4 now contains the argument, tabulates all four tracked genotype files, and separates
tracked-in-git from served-to-the-public - which turned out to matter, because a retired payload was still
being served for no demo benefit. `RI11` makes "grep the cited section for the cited figure" a row.

**Two measurements that changed a claim rather than confirming one.**

`node-seal` had been recorded as "the constraint" for several rounds without anyone trying it. It pins a
FORK of SEAL whose divergence from v4.1.2 is **purely additive** - 1,005 lines of Emscripten embind and
CMake glue, no crypto source touched. Taking `microsoft/SEAL` v4.4.3, adding that binding layer and
building to WASM: **zero errors**, `libseal-4.4.a` produced. The blocker that stopped the first attempts
was not SEAL's - `defines.h` tests the bare `EMSCRIPTEN` macro, byte-identical in both versions, and emcc
6.0.6 defines only `__EMSCRIPTEN__`. So a bump is a build flag plus a submodule re-point, and node-seal's
own build would fail the same way at 4.1.2 on a current emsdk. Not verified and so not claimed: a CKKS
round trip through the linked module.

And the HE-genomics literature falsifies this project's own framing in the direction of understating it.
`registry.py` explained T1 smallness by homomorphic cost; Knight et al. run polygenic scoring under HE
over **110,000 SNPs on a single CPU**. So `genomics.prs` is small because PGS000004 has 313 variants -
Mavaddat 2018's property, not CKKS's. The cost argument survives where the model has depth and was
over-generalised to a linear score, which read as rigour.

**What Round 31 got right and is worth keeping:** every one of these was found by running or deploying,
not by reading. The pipeline split needed the loader run to see it; the empty-snapshot hole needed the
file emptied; the tree-attribution sentence needed the page loaded twice, because the first fix rendered
it nowhere and a diff review would have passed it.

## Round 33: the count went up, which is the one thing the gate forbids

**Round 32 closed three items and opened at least six with no resolving condition.** The gate above has
three clauses and this failed the two that are supposed to be the easy ones: every deferral records its
condition, and the count does not increase. It did not even fail quietly - the Round 32 plan named two
of the new deferrals itself, wrote "give each a condition or reclassify", and then did neither. **An
instruction a plan issues to itself and does not execute is the same defect as a commit message
describing work that is not in the commit**, which this file records twice about the checklist. The
plan is read once and the artefact is read forever, so the artefact is where the instruction has to
land.

Every item below now carries either a condition that is externally checkable or a reclassification as a
decision with a reopening condition. Each was put through `QC16` first: ask what would happen if the
condition were satisfied tomorrow, and if the answer is "still blocked", the condition is decoration.
**Four failed that test and are reclassified rather than conditioned, and three collapsed into one
item**, which is how the count comes down instead of being renumbered.

### The condition-free items opened in Round 32

**1. The medical latent-space encoder, and an artifact citing a record that does not contain it.**
`models/metrics.json` (`medical_fl.student.baseline_gap_note`) and its mirror in
`web/src/lib/config.defaults.json` both say Kim et al. (arXiv:2506.15258) is "recorded as a falsifiable
trigger in the additional-model decision". It is not. That decision's trigger table in
`docs/browser-verification-checklist.md` has **five rows** - bootstrapped CKKS CNN, labelled QKD attack
corpus, quantum kernel at 8 qubits, encrypted transformer on finance tabular, an encrypted BreastMNIST
result above this one - and none of them concerns latent-space encoding or a VQGAN. `references/REFERENCES.md`
repeats the same claim. So three artifacts assert a record, and the record does not exist. **This is
the Round 32 finding about DATA_LICENSES section 4 in a second place**: the appeal to an authority reads
exactly like a checked one, and nothing checks that the authority contains the thing appealed to.

The checklist is owned by another worker this round, so the fix is recorded rather than made.
**Condition, in two parts, both greppable:** a sixth row is added to that trigger table naming the
latent-encoder route with the measurement that currently blocks it, and the `baseline_gap_note` stops
asserting the record until the row exists - "not recorded anywhere yet" is a true sentence and costs
nothing. The row's own content when it is written: *an encoder whose latent fits 4096 CKKS slots at
multiplicative depth 1 and which runs under `onnxruntime-web`* - the paper's own regime is chest X-ray
at downsampling factor 8, and $`28 \times 28`$ at factor 8 is $`3.5 \times 3.5`$, so whether the technique transfers to this
input size at all is the open measurement and must be stated as unmeasured rather than assumed either
way.

**2. Tailor, the no-MPC exact-ReLU design - RECLASSIFIED as a decision.** IACR ePrint 2026/1551 is
recorded in `docs/architecture.md` as "an alternative design with its trade-off" and appears on no
list, so it was carried without being carried. `QC16` retires the condition anyone would write for it:
if Tailor were adopted tomorrow the demo could not load it. Its backends are **TFHE and FINAL**, and
the only HE library this project's browser tier can load is `node-seal`, which exposes `bfv`, `bgv` and
`ckks` and no TFHE at all. So the blocker is not the 222 s server measurement against a page-interaction
budget, which is what the architecture note leads with - it is that there is no browser artefact to
evaluate. **This is the Rust/tfhe-rs decline above, applied to a second artefact**, and it should carry
the same reopening condition: *a TFHE or FINAL implementation that loads in a browser tab and
EVALUATES - not merely keygen, encrypt and decrypt - and evaluates one exact ReLU inside a page
interaction.* Recorded as a decision so the architecture note stops being the only place it lives.

**3. Quantum crosstalk in the SDN controller - CONDITIONED, and it is in scope.** `src/qsh/qkd/sdn_controller.py`
contains no crosstalk term (measured: zero occurrences of the string), while Konteli et al.
(arXiv:2607.24299) publish all-to-all quantum-level crosstalk on a **commercial** $`16 \times 16`$ MEMS switch with
the impact expressed directly in decoy-state BB84 terms. The tempting decline is that this project's
quantum layer is simulated, so a physical-layer penalty is out of scope. That is wrong, and checking it
is what makes the condition writable: `qkd/decoy_reference.py` already carries a **background-count**
term and reproduces Ma et al. against it. Crosstalk enters as a background-count contribution, so this
is a parameter with a measured external source, not a new mechanism. **Condition:** the per-link budget
in `sdn_controller.py` gains a crosstalk-sourced background contribution taken from arXiv:2607.24299,
and the item is resolved when a switched multi-user allocation reports a **different** secure key rate
from an unswitched one - a term that changes no output is the defect this project treats as serious, so
the test is the delta and not the presence of the code.

**4 and 10 and part of 9 are one item, and that is the finding.** The two 2026 QKD proofs on the
deferred list are a matched pair - Sixto et al. (arXiv:2606.29943), a decoy-state proof with transmitter
and receiver imperfections, and Navarrete et al. (arXiv:2608.09674), a receiver-leakage proof for BB84 with
an ideal single-photon source, four authors shared, the second posted the same day as the already-cited
2608.09793 - and the first supersedes the Ma, Qi, Zhao and Lo (2005) baseline that
`qkd/bb84.py::_decoy_secure_fraction` and `qkd/decoy_reference.py` rest on, the second only with a
decoy-state analysis added (corrected 2026-11-29 on both papers' text: Navarrete et al. name decoy states
only as an extension and do not cite Ma et al.). `references/REFERENCES.md`
ends the Sixto entry with "the honest statement is that the demo has not adopted it", which is honest
and is not a condition. Carrying them as two items, plus "hardware QKD field test" as a third, is
double and triple counting, because **all three are gated on the same missing thing**.

`QC16` finds it: if either proof were "adopted" tomorrow, nothing on the page could change, because
their inputs are **device characterisation parameters** - state-preparation flaw magnitude, side-channel
state distinguishability, detection-efficiency mismatch - and this repository has no device. Adopting
the proof would mean inventing the numbers the proof exists to bound, which is the move this project
refuses everywhere else. So it is one item, gated on characterisation, and **it is reclassified as a
decision with a condition that does not need a device**, because a version is reachable without one:

> **Condition:** publish, beside the Ma et al. secure-key figure, what the 2026 bounds do to it at
> **one stated parameter point** - one assumed state-preparation flaw magnitude, one assumed mismatch -
> labelled *modelled, not measured*, so the reader learns the direction and rough size of the penalty
> rather than being told a 2005 number is current. If a characterised hardware link ever exists, adopt
> Sixto and Navarrete together in place of Ma et al. in that same round, because that is the round in
> which the inputs exist.

That condition can be satisfied in a day and it cannot be satisfied by decoration, which is the test.

**The `trojan_horse` / `wavelength_trojan` half of item 4 is a separate and smaller thing, and the
reference entry states it slightly too strongly.** Those are attack CLASSES in a synthetic IDS corpus -
five-tuples in `src/qsh/qml_ids/attacks.py`, mirrored in `web/src/lib/clientIDS.ts` - and a synthetic
label generator does not need a security proof. What it needs is a stated provenance for its numbers.
**Condition:** each class's five-tuple names the source its magnitudes come from, and where the
magnitude is this project's own choice the class says so in the same line. Greppable, and it closes the
real gap, which is unattributed numbers rather than a missing proof.

**5. The second same-day quantum Executive Order - RECLASSIFIED, with a dated reopening condition.**
Recorded in `references/REFERENCES.md` as "cited nowhere here", with the reason given as the appearance
problem: a roadmap citing one of two same-day quantum EOs looks like it missed one. Read at the primary
source rather than left as an appearance question. It is **EO 14413, "Ushering in the Next Frontier of
Quantum Innovation", signed 2026-06-22, published 2026-06-25 at 91 FR 38487**, five pages, eleven
sections: national strategy, quantum computing for scientific discovery, sensors and networks, supply
chains, technology protection, workforce, international engagement, reports.

It is **not** a cryptographic-migration instrument - that is EO 14412 at 91 FR 38483, which this
repository already cites correctly and whose number the secondary sources get wrong. The one place
14413 touches this at all is **section 4(f)**, which directs an intelligence assessment of the national
security implications of commercial quantum computers increasing in scale and performance, "such as the
implications for the migration to post-quantum cryptography". That is a reporting directive to named
officials, and it imposes no obligation on any system. **So: declined for scope as a roadmap instrument, and it should be cited in
one line for exactly that reason** - the citation's job is to record that it was read and found not to
apply, which is the opposite of missing it. `docs/pqc-roadmap.md` is owned elsewhere this round, so the
line is recorded here and not written there.

**Reopening condition, and it is a date rather than a hope:** section 3(a) directs an update to the
National Quantum Strategy within **180 days**, so about **2026-12-19**. If that update, or section 5's
quantum-network work, carries a migration or deployment directive, 14413 becomes a roadmap instrument
and must be cited as one. Re-check on that date.

**6. `RI9`'s five-way re-validation - and the premise that it was never run is WRONG. It was run and
never recorded, which is a different and worse defect.** The Round 32 commit `3de8599` states it
outright: *"Five ways, measured: clean 0, empty 1, truncated 1, tampered 1, missing 1. The hash fires
first on the vendored path, so the count is the second line rather than the first, and the comment says
so."* Meanwhile `RI9` in the checklist still reads as an instruction to re-validate five ways,
`docs/verification-log.md` carries nothing, and the record below in "Verification assets added in Rounds
22-23" still lists **three**. **So this is the THIRD time a commit message here has described work that
no artifact records** - after the two checklist cases in Round 29 - and it is the first time the work
was actually done. The lesson sharpens rather than repeats: the previous two were commits describing
work that had not happened, and this one is a commit describing work that had. **From the tree, those
two look identical.** A measurement that exists only in a commit message is not a record, because
nothing reads commit messages when checking whether a claim holds.

The outstanding requirement is therefore not to run the five - it is to put them where the register says
gate results live, and to reconcile three documents that disagree about whether it happened.

The mechanism is worth writing down because it is a good example of a fix invalidating a test rather
than a claim. Round 32 added a SHA-256 assertion on the vendored gzip, and it runs **inside
`loadVectors`, before `gunzipSync`**. The third recorded re-validation was a well-formed key smuggled
into the malformed set, reported as exit 1 with "779 rejected, 1 accepted" - and 779 + 1 = 780, which is
exactly the ML-KEM-768 count, so that test was constructed to keep the count unchanged. That is
precisely the case the count assertion cannot catch and the hash can. **The hash now fires first and
prints a hash mismatch, so the "779 rejected, 1 accepted" line cannot be produced on the vendored path
at all.** The script's own comment says the hash catches empty, truncated and tampered files alike, and
that is measured; nobody then went back to the record that quotes the superseded output.

**Condition:** all five re-validations - clean exit 0, empty exit 1, truncated exit 1, tampered exit 1,
missing exit 1 - recorded in `docs/verification-log.md` with each exit code and each printed message.
Round 32 ran them and recorded them only in commit `3de8599`, so the condition is a transcription rather
than a measurement, and it is written into the Round 32 entry of that file in Round 33.

**One thing does still need measuring, and it is the case the five-way list quietly replaced.** The
"smuggled well-formed key" test and the "tampered" test are not the same test. Tampering is caught by the
hash, which is why it exits 1; a smuggled key was the test of whether the CHECK ITSELF can distinguish
779 rejections from 780, and that is now unreachable on the vendored path. To exercise it at all, the
record has to state **how it got past the hash** - either re-vendor with the recomputed hash, so the
count assertion is the line of defence under test, or use `--live`, where there is no hash to check.
Naming the technique is part of the record, because a five-way list that silently substitutes an easier
case for a harder one is exactly the shape `RI9` exists to catch.

### The older items that never had a condition

**7. Malicious-secure MPC - and the premise that this is the longest-carried deferral is WRONG in the
direction this project cares about.** "Deferred since Round 1, no condition in any document" is what the
ledger says, and the ledger is the last place still saying it. The blanket sentence in "What this
project cannot verify" - "The security model is semi-honest. Malicious security was designated in Round
1 and never built" - is **false about the browser's non-linear layer**, and it has been false for
several rounds while three other documents described the real state correctly.

`web/src/lib/clientMPC.ts` runs `mpc-framework` over `emp-wasm-engine`, and `emp-wasm` is a WASM build
of **`emp-toolkit/emp-ag2pc` and `emp-agmpc`** - authenticated garbling, Wang, Ranellucci and Katz, CCS
2017, IACR ePrint 2017/030, whose title is literally "Authenticated Garbling and Efficient **Maliciously
Secure** Two-Party Computation". `docs/architecture.md`, `docs/crypto-agility.md` and
`docs/threat-model.md` all call it authenticated garbling; this register generalised "semi-honest" over
the whole project from the paths where it is true. **Same shape as the SEAL 4.4.0 advisory: the register
was wrong in the understating direction, while the documents an audit would have flagged as
overclaiming were right.**

What is genuinely semi-honest, and is now scoped rather than generalised: MPyC / Shamir in
`src/qsh/mpc/secret_inference.py` (the server tier), the keyed-hash PSI, and `src/qsh/qsmpc/qot.py`.
And the honest caveat on the malicious-secure path is not about the protocol: both parties share one JS
heap, so the party separation is notional and this is a demonstration of a malicious-secure protocol
rather than two mutually distrusting hosts. That caveat is already at `clientMPC.ts:10-12`.

The residual is what `README.md` says it is, and the README's parenthetical was **more precise than
this register's sentence**: PQ-OPRF PSI and **identifiable** abort. Authenticated garbling gives
security with abort and does not identify the aborting party. **Condition:** a post-quantum OPRF with a
browser-loadable implementation, and a protocol providing identifiable abort - each named with the
library that would supply it, at the point where it is claimed. Until one of those exists the residual
is two named cryptographic primitives that are absent, which is a decision, not a task.

**8. ETSI GS QKD 014 mutual TLS - RECLASSIFIED, because the stated condition was never the binding
one.** This is a clean `QC16` case. If client certificates were provisioned tomorrow the item would not
move, because **there is nothing to attach them to**: `src/qsh/qkd/kme.py` is an in-process Python
object, `api/` exposes no KME route at all, and the module's own `authentication_note()` says so - "this
in-process KME has no transport to attach that to". Mutual TLS is a transport property and this KME has
no transport. **Reopening condition:** if the KME is ever exposed over HTTP, mTLS with the SAE identity
taken from the client certificate goes in **the same change** - the two must not be separable, because
a reachable KME whose SAE identity is a parameter is worse than an in-process one that says so.
Greppable: a KME route in `api/` without mTLS is the failure.

**9. The three README residual gaps - and only one of the three is an independent item.** `README.md`
listed "hardware QKD field test (vs the BB84 simulator); larger fault-tolerant QHE; production
bootstrapping throughput" with no conditions and no dates, next to "malicious-secure MPC (PQ-OPRF PSI +
identifiable abort)". Listing them as four independent gaps inflates the count, because one is a boundary
of the deliverable, one is downstream of a decision already recorded above, and only the third stands on
its own:

- *hardware QKD field test* is the same gate as items 4 and 10 above - no characterised device - and this
  file already carries the decision in "What this project cannot verify": no QKD hardware exists here
  and there will be no browser API for it. It is a **boundary of the deliverable, not a gap in it**.
  Definition of done if it ever happens, so it is not an open-ended wish: the first thing published is
  the measured QBER against `decoy_reference.py`'s prediction for the same link budget.
- *production bootstrapping throughput* is downstream of the OpenFHE `EvalBootstrapSetup` SIGSEGV
  decision above, which is already recorded as a permanent workaround on this host distribution. A
  throughput figure needs the bootstrap path to run. **Condition:** publish the figure when `make
  test-all` completes without the segfault, or when the HEonGPU collective-bootstrap path is benchmarked
  end to end - one item, gated on a thing already decided, not a second independent item.
- *larger fault-tolerant QHE* is the only one of the three that is genuinely its own item. Today's
  `t_count()` is a labelled Solovay-Kitaev estimate of a fault-tolerant deployment's cost, not an
  executed count. **Condition:** replace the estimate with an executed count when a backend exposing
  logical, error-corrected qubits is addressable from PennyLane. Externally checkable against a provider
  backend list, and if it were satisfied tomorrow the item would move.

**11. The four metadata-only arXiv entries - CONDITIONED with a deadline, because that is what they were
missing.** arXiv:2604.04783, 2602.11470, 2512.11269 and 2602.22229 are labelled honestly in
`references/REFERENCES.md` - "abstracts not individually opened, so no number from these four should be
quoted" - and that label is doing real work. What they lacked is any way to stop being in that state.
**Condition:** an entry is promoted only when a number from it is quoted **with the section or page it
came from**, and any entry not promoted by **Round 35** is removed. Both halves are greppable, and the
deadline is the point: an honest label with no deadline is a permanent resident. The Julia decision in
`README.md`, taken in this same round, is what that looks like after twenty-nine rounds - deferred with
no condition attached, so it could not even fail the three-round rule.

**DEADLINE EXECUTED Round 39.** None of the four was ever promoted, so all four were removed from
`references/REFERENCES.md`; the arXiv IDs survive in one sentence there for anyone re-opening the
search. It ran three rounds late, and the reason is the finding: the rule was correct, greppable and
had **no executor**, so it was discharged only when someone happened to read the paragraph. That is
the same shape as `DP7` - a checklist row that was right and ignored for five consecutive rounds -
and as the disclosure that shipped four times with the wrong scope. A rule nobody is obliged to run
is an intention, not a control. `tests/test_register_deadlines.py` now parses this file for its own
`by **Round N**` sentences and fails once one passes undischarged, so the next deadline is enforced
by the suite rather than by memory. The stamp above is the only thing that discharges one; the first
draft of that test exempted paragraphs containing "promoted" or "removed", which is what a
conditioning sentence says, so it passed while this very deadline was three rounds overdue.

### Two corrections to this file's own register, found while writing the above

**The staged-PRS paragraph was describing a state that ended in Round 31**, and Round 32 fixed the
identical sentence in `src/qsh/data/loaders.py` while leaving this copy. Corrected in place, in the Round
29 section above. This is the third instance of this file's own lesson - a register of open items needs
the same staleness check as any other document - and the third instance is the one that should end the
argument that it is bad luck.

**The Round 28 circuit-privacy retraction and its standing prohibition were unmarked as superseded for
three rounds**, and this was the one place where the DOCUMENTATION was weaker than the implementation.
Everywhere else in this project the risk runs the other way. Marked in place in the Round 28 section
above, with the Round 28 text kept as history.

### Two decisions taken outside this file in the same round, recorded here so the register is complete

- **Quantum Risk / Readiness Indices: DECLINED**, in
  [`references/security-scoring-fact-check.md`](../references/security-scoring-fact-check.md). Named in the
  instruction that drove the security-scoring work, then absent from the whole repository while the other
  four candidates got written verdicts. Several citable instruments do exist under that name - a national
  agency self-assessment, a central-bank sector index, two vendor indices, a maturity model, and Mosca's
  x + y > z inequality - and every one of them scores an **organisation's migration programme**, where
  this project's surface is one run of a cryptographic pipeline. Reopening condition recorded there.
- **Julia: DECLINED**, in [`docs/development.md`](development.md) since Round 80 (in the README before
  that; pointer corrected 2026-10-30). No in-browser path exists and no numerical gap exists for it
  to close. Reopening condition recorded there, and it requires both halves so it can actually fire.

## Rounds 34-36, and the three rounds this register was not written in

**This section exists because the register stopped.** The rule stated above - an item deferred three
rounds must be done or reclassified - is enforced by writing it down, and Rounds 34, 35 and 36 were
not written down. The standing per-round request then arrived four times asking for items this
document already had answers for.

### Round 34 - OpenFHE bootstrapping, and a backend that degraded silently

Recorded in `docs/verification-log.md`. The finding that belongs here: `use_bootstrap=True` wrapped
its setup in `except Exception: self.bootstrap_enabled = False`, so a hard failure and an absent
feature produced the identical state, and the test read that state and skipped. It now raises.

### Round 35 - four checks defined and none of them run

`QK4`-`QK7` were added to the checklist and merged without being executed, and without a verification
log entry. `QK4`, `QK5` and `QK7` were measured in Round 36 and pass. **`QK6` could not be run at
all**: it asked for monotonicity in `mu`, which has no control on any page, so half of it was never
exercisable by a person. It moved into `npm run check:qkd`.

The generalisable form, and it is the reason this section is late: **the round that writes a check is
not the round that runs it, and nothing forced the second half.** `RT9` closes that loop for content
defects; nothing closed it for newly-added rows.

### Round 36 - three pages stated a security property the run did not provide

The axis was per-use-case security communication. Measured: `pqc_handshake`, `qkd_key_agreement`,
`satellite_qkd`, `qsmpc_compute`, `federated_training` and `_sessionKey` had **zero occurrences each**
in the whole checklist. Three false claims followed from nobody having looked:

- the diagram drew "pairwise masking (demo keys)" over a plaintext weighted mean, with
  `secureAgg: true` a literal on the return line. Now implemented (Bonawitz, CCS 2017) and gated by
  `npm run check:qfl`.
- the QSDC eavesdrop check was unreachable - `link_budget_limited` was 1 at every setting - so a
  full-strength eavesdropper drew "QSDC direct telemetry" with a completion tick. The budget terms
  are now controls and the check fires at 1 km / 3 dB / Eve 0.40.
- the telecom QKD arrow and its party box both claimed an eavesdropper while `qkd_eve` defaults to
  0.0.

Unclamping the QSDC secrecy capacity exposed what the clamp had hidden: **the same nominal 800 km
downlink was 24.48 dB in the browser and 28.0 dB in the reference implementation**, which still
applied the linear law the browser had rejected. Both sides had been reporting "0".

## Decisions, part two: the four standing asks

Same format as the register above - the decision, why, and what would reopen it. These four arrive in
every one of the owner's orders and had no entry here, which is why they arrive in every order.

**Published models versus current MPC-FHE research: ANSWERED, and the answer is stable.**
`references/model-choice-vs-2026-practice.md` checks all five verticals against 2025-2026 encrypted
inference literature with a paper-count table. Finance is the sharp case: across verified papers the
architecture distribution is ~10 tree ensembles, ~5 linear/SVM, ~2 small MLPs, and **zero**
transformers or tabular foundation models on a finance benchmark. This project publishes an XGBoost
teacher and a 33-parameter logistic student under CKKS - squarely what the field evaluates.
*Reopens if* a verified paper benchmarks encrypted inference on a finance tabular task with a
different architecture class.

**An additional ML model: DECLINED per option, with measurements.**
`references/model-strategy-decision.md`. The encrypted tier evaluates 20-3,226 parameters because
CKKS at `poly_modulus_degree` 8192 gives one multiplicative level; no pretrained model exists at that
size, and a downloaded model would be distilled the same way (this round read "the teachers already sit at or above their published baselines", which holds for resnet18 alone; see `references/model-strategy-decision.md`). *Reopens if* bootstrapping
lands in the browser tier, which would change the parameter budget rather than the preference.

**Metric choice against 2026 practice: ANSWERED, and two of the five choices are
defensible-but-not-best-practice rather than correct.**
[`references/2026-metric-practice-fact-check.md`](../references/2026-metric-practice-fact-check.md)
resolves every arXiv ID it cites and drops the ones that did not resolve. Two findings this project
acts on: tuning a screening threshold on F1 degenerates to all-positive when discrimination is weak,
which is a **2014 theorem** (Lipton, Elkan & Narayanaswamy, arXiv:1402.1892, ECML-PKDD 2014) rather
than a local surprise - the sweep that hit it reproduced it exactly. And **Youden's J, which replaced
F1 here, is not what current practice recommends**: Van Calster et al. (STRATOS TG6, Lancet Digital
Health 2025;7(12)) find all classification measures improper at thresholds other than 0.5 or the
prevalence. *Reopens if* a decision-curve or net-benefit readout is added to a use-case page, which
is the direction that document points.

**This entry exists because the document was an ORPHAN.** No tracked file pointed at it, so the
question it answers - "are these metric choices current?" - could only be re-asked. It was linked
from the gitignored checklist, which does not ship, and a planning sweep reported the set as clean
because the check written for it could not fail. `DC1` now runs over tracked files only.

**QCNN against literature numbers: RECLASSIFIED from declined to done, Round 37.** The stated reason
- "no published QCNN reports this circuit on this data" - was true of the circuit and false of the
data. `QC18`-`QC20` and `references/qcnn-vs-published-wdbc.md` carry the comparison against Sci Rep
14 (2024) DOI 10.1038/s41598-024-74778-7 with the three differences that must travel with it.
*Reopens if* a published QCNN result on WDBC states its qubit count, depth, encoding and feature
subset on a held-out test split, which would allow a matched comparison instead of an annotated one.

**2D plots of private inference against test data: DONE, Round 37.** The five scatters plotted the
INPUT corpus and never an inference result, and the one file that is its model's training corpus
belongs to the only use case that runs no private inference. `EncryptedAgreementChart` now draws the
encrypted score against the plaintext score per held-out row. *Reopens if* a use case gains a private
inference path whose output is not linear, since the batching that makes it affordable is specific to
the packed linear layer.

## Round 38: the round measured its own plan and found it wrong twice

Two of this round's own premises did not survive being measured. Recording that is the point of this
register.

**Per-rotation cost was to be "one division away".** The plan proposed
`fhe_linear_ms / fhe_dense_rotations`, both of which the page already prints beside each other.
`fhe_linear_ms` is the measured wall-clock multiplied by `benchScale()` for the selected model size,
while the rotation count is raw, so on genomics that division reads 159.9 ms per rotation against a
measured 3.18. `rotateVector` is now timed directly, and `fhe_linear_measured_ms` and
`fhe_bench_scale` render beside `fhe_linear_ms` so the projection is decomposable. Rows `PF1`-`PF7`.

**No comparable published figure was expected to exist.** The plan intended to record the absence as
the finding. One does exist: node-seal's own `BENCHMARK.md` publishes CKKS rotation timings in
Chrome, Firefox and Safari at both ring degrees. The measurement here is 3.10-3.24 ms per rotation
against its 6.83 ms Chrome figure at ring 8192, a comparison the two parameter sets support; the
16384 rows are NOT comparable, because the published modulus is 438 bits against 200 here, and that
is stated rather than quietly averaged over. Both comparators were fetched and read directly -
[`encrypted-inference-performance.md`](../references/encrypted-inference-performance.md) quotes the
rotation rows verbatim.

**A claim this round refuted, and then had to un-refute.** The round reported that "key-switching
dominates CKKS cost" held for the dense layer at 57% and failed for the convolution at 10%, and
rewrote three comments accordingly. The 10% divided the convolution block's rotation time by the
WHOLE student's wall-clock, because `encryptedStudentInference` returns `{...conv, fheMs}` - the
spread carries the conv block's rotation figures and `fheMs` is overridden with the total. Measured
with the scopes separated: **57% dense, 70% convolution, 86% the student's dense layers**, summing
to the total exactly. Key-switching dominates everywhere; the comments are restored and now carry
the measurement. `PF7` and the scope-named metrics keep the two apart.

This was caught by an adversarial review of the round's own diff, not by a test or by looking at the
page - every figure rendered plausibly. The round existed to ask "over what set is this number
computed, and does the sentence beside it describe that set"; it had asked that of the code it was
fixing and not of the code it was adding.

**The ring degree: raised to 16384, measured, reverted.** Every FHE figure roughly doubled - keygen
255 to 477 ms on the first click, per-rotation 3.10 to 6.73, precision 25 to 24 bits - and the
realised benefit measured zero: the medical convolution still packed one image because nothing asks
it for two, and the linear batch's 512 to 1024 rows went unused because finance offers 400 and
genomics 30. **Decided** at the user's direction: value back to 8192, wiring kept. *Reopens* when
batched convolution exists to spend the slots on, at which point it is one line in `config.yaml` and
one in `defaults.py`.

**The medical batched-convolution figure: DEFERRED, with the arithmetic that decides it.** This was
the item the ring change existed to serve, and it is recorded separately rather than as a clause
inside that decision, because a reader asking "what happened to it?" should not have to find it
there. The student's encrypted convolution needs 3,136 slots per image - a $`14 \times 14`$ image padded to
$`16 \times 16`$, a $`3 \times 3`$ kernel giving 196 patches at a 16-slot block - so ring 8192 holds one image and ring
16384 would hold two. Two points is not a figure, and medical already carries a 400-row linear
agreement chart, so the marginal reader gains nothing while every FHE number on the page doubles.
Building it properly needs explicit chunking across ciphertexts, which pays linear homomorphic cost
per chunk and has to report that cost rather than hide it behind one number - the same reason
`encryptedConv2d` throws today instead of tiling silently.

*Reopens if* either of two things becomes true: the encrypted convolution is batched across
ciphertexts with the per-chunk cost surfaced, at which point the ring raise pays for itself and both
land together; or medical's linear agreement chart is removed, which would make even a two-point
convolution figure the only encrypted-vs-plaintext evidence that page has.

**The wiring is the durable result.** `FHEConfig.poly_modulus_degree` had no reader anywhere in
`src/`; the value the TenSEAL backend ran came from its own default arguments, the browser's came
from a literal in `clientFHE.ts`, and the report PRINTED a literal inside `build_data.py`. Four
copies, one dead field, agreeing only because nobody had changed one. Rows `PS1`-`PS4` and
`tests/test_fhe_parameters_single_source.py`.

**And the trap that caught the author, which is why `PS4` exists.** Raising the ring in
`defaults.py` alone changed nothing: `load_config()` overlays `config.yaml`, so the export script
rewrote the JSON with the old value and exited 0, the report regenerated with the old value and
exited 0, and the bundle rebuilt with the old value. An inert edit with three successful exit
statuses behind it - the `DP2` failure mode with no failure to hide.

**Encrypting the model the page explains.** Finance and genomics reported a class from the bundled
real model, drew SHAP bars labelled "real bundled model", and computed every `encrypted_*` figure
from a demo weight pattern that appeared nowhere else on the page. Verifying the fix surfaced three
more defects in numbers already being published - a metric key written twice with different values,
a mismatch count with no margin beside it, and a caption whose scope was narrower than its sentence.
Rows `MS1`-`MS5`.

## Round 39: the round that reconciled Round 38 with itself

Round 38 fixed a cross-language crypto defect across five sites and, in the same round, **introduced
a new one**. It also left no trace of any of that work here: when Round 39 opened, `grep -c "SP
800-227\|combiner"` over this file returned **0**. The round's largest finding was absent from the
artefact whose entire purpose is that the standing per-round asks need not be re-derived, because
the register is written last, when the round is already long.

**The hybrid-KEM combiner: backend and browser derived DIFFERENT session keys for two rounds.**
Round 38 hardened the combiner toward NIST SP 800-227 section 4.6.3, which requires the ciphertexts
in the derivation for the IND-CCA-preserving property, and separately added an output-length tag so
a 32-byte session key cannot be a prefix of a longer QOTP pad - HKDF-Expand for `L` bytes is a
prefix of its own expansion for any `L' > L`. The tag went into `src/qsh/pqc/hybrid_kem.py` and into
**none** of the three browser sites. Measured, not argued:

```
python info : qsh/hybrid-kem/v2 ML-KEM-768+X25519/L32|<transcript>
browser info: qsh/hybrid-kem/v2 ML-KEM-768+X25519|<transcript>
same session key?  False
```

Three shipped strings asserted the opposite, one of them rendered in the Validations panel. The
commit that introduced the divergence is the one **immediately after** a commit message reading
*"All four sites change together - they must, or backend and browser derive different keys."* The
existing binding test was Python-only, so nothing could catch it.

*What was actually wrong* was not the missing tag - it was that the same value had four definitions.
Round 39 gave it **one**: `web/src/lib/hybridCombiner.ts` holds the browser's single definition, and
`web/scripts/check_hybrid_combiner.mjs` reproduces committed Python vectors **through the real
browser module** - not through a re-implementation, which would have agreed with itself while the
browser drifted. Its fifth check greps the tree and fails if the scheme literal appears in more than
one module, so the four-definition state cannot return. `scripts/export_combiner_vectors.py`
generates the vectors from the production Python function, and CI diffs them, so a Python-side
change that is not regenerated turns the parity gate red instead of leaving it green and wrong.

**The backend logged a QKD mix that never happened.** `standard_stages()` ran `PQCHandshakeStage`
**before** `QKDKeyAgreementStage`; the handshake read `ctx.data.get("qkd_key")`, which is `None` at
that point, and the QKD stage then stored a key with no reader anywhere in `src/`, `web/src` or
`api/` while logging *"mixed into session"*. `SatelliteQKDStage` had the same defect with a quieter
symptom. **Scoped honestly:** live in the full deployment, and **not** page-visible in the
client-only public demo, whose `securityFacts` reports secure bits as a measurement and claims no
mix. Fixed by folding the derived key into the live channels rather than by reordering the stages,
so a run that yields under 256 secure bits still degrades to PQC-only exactly as before - the fold
only **adds** the mix on runs where QKD succeeded. `tests/test_qkd_is_mixed_in.py` asserts on the
key bytes and not on the log line, parameterised over both pipelines, because a test that greps the
log passes as soon as the wording is fixed.

**The expired rule, and why a rule needs an executor.** See item 11 above: a deadline this register
set on itself ran three rounds past its date because nothing was obliged to check it.
`tests/test_register_deadlines.py` now enforces every `by **Round N**` sentence in this file. Its
own first draft **passed on the overdue deadline**, because it exempted any paragraph containing
"promoted" or "removed" and that is what a conditioning sentence says. That is this project's
tautology class - a check whose predicate cannot fail - for the fourth time, and the first time it
was caught before the commit rather than a round later.

**Documents that disagreed with the code and with each other.** Round 38 published corrected numbers
without retracting the superseded ones in the same breath, so both stood. The scope error was in the
document that exists to correct scope errors: *"1,269 ms (of which 579 ms is the encrypted
convolution)"*, where 579 ms is the whole student and the convolution measured 84 ms. The withdrawn
`fhe_conv_rotation_share 0.10` was still tabulated under "what the deployed run shows", 26 lines
above its own retraction. The retracted uncontrolled keygen pair survived in two files beside the
controlled one. `docs/crypto-agility.md` described the combiner as *"ML-KEM XOR X25519"* - never
true of this code, in the canonical document for the KEM registry, sixteen rounds stale. Each is now
corrected **in place with its provenance**, and where the file is a log the superseded figure is
marked rather than deleted, because a log that edits its own history is not a log.

**Three claim-accuracy defects found by inventory, recorded as conditioned decisions rather than
half-fixed.** A 44-site sweep of key derivation and crypto claims produced seven candidates. Two were
live and are fixed above; one was refuted by a runtime probe (`stages.py`'s zero-key default is
unreachable, because the handshake always precedes the stage and a failed stage aborts the run - it
was hardened anyway, since this round moved key material between stages and the cost is nothing); one
is the ITS combiner. The remaining three are each a sentence claiming more than the code does, in
paths the public demo either does not reach or does not depend on, and each needs its own
justification rather than a blanket sweep:

- **`src/qsh/qkd/kme.py` says keys come from "this project's QRNG + extractor path"; `get_key` calls
  `secrets.token_bytes`.** The claim appears twice - the module docstring and a user-visible
  `status_extension` note - and the project genuinely has the path being claimed, under
  `src/qsh/qrng/`. So this is not a wording slip to paper over: it is a choice between wiring the KME
  to the QRNG path or saying it uses the OS CSPRNG. **Deferred, not declined**, because changing key
  generation is a behavioural change and no API route constructs a `KeyManagementEntity` today -
  reachability is tests only, plus a browser mirror of the status string. *Reopens the moment any
  route or page reaches it*, since a false provenance sentence in a rendered status body is a
  different severity from one in a docstring.
- **`src/qsh/qsmpc/qot.py` binds its commitment to `_` and never opens it**, while the module
  docstring cites "a SHA-256 commitment" as a source of obliviousness. Unreachable from both the demo
  and the orchestration - the stage imports only the PSI functions - so nothing renders this claim.
  *Reopens if* `quantum_oblivious_transfer` gains any caller outside `tests/`.
- **`web/src/lib/quantumSim.ts` calls a mulberry32 frame a "QOTP perfect-hiding mask"**, keyed on the
  user-visible run seed. Reachable from the public demo. "Perfect hiding" is an information-theoretic
  term and a 32-bit-state non-cryptographic PRG keyed on a value the visitor can type does not
  provide it. This is the smallest and most clearly wrong of the three, and it is recorded rather
  than reworded in the same pass **because a wording change here needs to be made once, correctly,
  against what the demonstration actually supports** - the surrounding code already documents that
  this path is a QOTP-hiding and T-count demonstration rather than a predictor. *Reopens next round
  as a wording fix, unconditionally* - it is page-reachable and no measurement is needed to settle it.
  **DEADLINE EXECUTED Round 40**, and not as the sentence above expected: reading the line changed
  the fix, because the quantum one-time pad genuinely IS perfectly hiding as a scheme. What was
  missing was the disclosure that the demo draws its mask from mulberry32 seeded by a value on the
  page, and that is what `quantumSim.ts:404-414` now carries. See "The claim that was true, and the
  fix that would have been wrong" in Round 40. Left visible rather than deleted because a promise
  that was kept in a different shape than it was made is worth more than a promise that vanished.

Recording all three with conditions rather than fixing two and forgetting the third is the point:
this round's own evidence is that an unconditioned item survives indefinitely.

**A gate added, never watched run, and unable to pass.** The "Combiner vectors are regenerated" step
that closes the stale-vector direction was put in the **web** job, which sets up Node and nothing
else. It failed with `ModuleNotFoundError: No module named 'oqs'` the first time it ever executed -
a round after being written, on the first push that ran it. `scripts/ci_local.sh` could not have
caught it and never could: the virtualenv is always on the path locally, so the identical command
passes. That is the local-green/CI-red asymmetry the script's own header exists to warn about,
reappearing inside the script written to close it.

Recorded rather than quietly moved, because the interesting part is not the misplacement. The step
was correct, its command was correct, and reading the diff it looked right - what was wrong was the
job it sat in, which is the one property a step's own text cannot show.
`tests/test_ci_steps_run_in_a_job_that_can_run_them.py` now parses the workflow and fails when a step
invokes an interpreter its job never installed; run against the commit CI rejected, it names that
step and that job. The local script gained the same check as its own last gate, so the two lists
agree again - which `CI4` has required all along and which nothing enforced.

*This sentence named "gate 13/13" until Round 40.* It was true when written and false one commit
later, because the same round added a fourteenth gate and renumbered the script. The renumbering was
caught by `tests/test_ci_local_step_numbering.py` - which guards the script, not prose about the
script - so a count in a document describing a count in code drifted with every gate green. That is
the third instance of a hand-written count going stale in two rounds, and the reason none is written
by hand any more: the sentence now names the position, not the number.

**A gate nobody has watched run has an unknown result, not a good one.** Three of this round's
findings are that sentence in different costumes: this one, the register deadline with no executor,
and the prefix legend under an instruction to regenerate.

**A fact-check that found one thing worth watching, and it is not a change.** Thirty searches over
2026-08-01 to 2026-08-14 returned the expected null against every claim here, verified at primary
sources rather than at coverage - SP 800-227's document history reads Draft 2025-01-07 and Final
2025-09-18 and nothing else. The exception is ePrint 2026/1591, a **preliminary draft** claiming a
polynomial-time quantum algorithm for the Dihedral Coset Problem, which composed with known
reductions would reach SVP and LWE. It is unrefereed, four of its proofs are marked "(Sketch)", its
final corollary rests on two "Personal Communication" citations, and a full-text search for any
deployed parameter set returns nothing.

It is recorded anyway, with the part that is uncomfortable rather than the part that is reassuring:
**the ML-KEM + X25519 hybrid is not a hedge against this risk.** X25519 already falls to Shor, so
ML-KEM is the only quantum-resistant leg, and a confirmed result reaching ML-KEM's concrete
parameters would not be survived by the hybrid. Neither condition holds today, no claim changes, and
`references/REFERENCES.md` carries the reopening conditions. Writing down the risk the design does
NOT cover is the reason this entry exists; a watch item that only lists reasons to relax is a
reassurance, not a record.

**And the round shipped its own class again, which is the entry that matters most here.** Putting the
QCNN on the same cost axis as CKKS meant timing `qcnnInferTrained`. It has **two** call sites -
`private_inference` for finance and medical, and `qml_ids` for telecom, which exists precisely
because telecom has no `private_inference` stage. Only the first was instrumented, so the telecom
page reported `primary_inference_backend = qcnn-trained` with no latency beside it, while the two
checklist rows written in the same commit asserted the latency renders on every such page. **Rows
that can only fail, added by the round whose stated job was removing rows that can only fail.**

Nothing available could have caught it: `tsc` was green, the Python suite was green, and all
thirteen local gates were green, because both branches are individually well-formed and the defect is
the RELATION between them. It was found by running the deployed telecom page and reading "inference
not run" - the fourth time this project has been saved by looking at the live site after every gate
agreed.

This is the fourth instance of one-fix-to-one-of-two-twins recorded here: the combiner length tag
(Python, not the browser), the ITS combiner PRG (SHAKE-256 against a SHA-256 chain), the federated
mask round index (TypeScript, not Python), and now this. So the response is the structural check
rather than a fifth careful read: `web/scripts/check_qcnn_metrics_at_every_site.mjs` finds every site
that CLAIMS the backend and requires the same metric set at each, keyed on the claim rather than on
the function name - because a call made only for comparison carries no such obligation. Seeded with
the real defect, it names the exact line.

**The generalisation this round is willing to defend.** When the same defect class appears three
times, stop fixing instances and write the invariant. Round 38's disclosure defect was shipped four
times with the scope wrong; the parity test written instead of a fifth fix **failed on its first
run** against a call site nobody had counted. The combiner gate did the same thing: it was written
to stop a known divergence and immediately proved the "one definition" property was not held.

## Round 40: claims that move numbers, and controls that move nothing

**The claim that was true, and the fix that would have been wrong.** Round 39 listed
`quantumSim.ts`'s "QOTP perfect-hiding mask" as a wording fix due this round. Reading it changed the
fix. The quantum one-time pad **is** perfectly hiding as a scheme, and ct/pt = 1 **is** its genuine
consequence, so deleting the phrase would have corrected a true statement. What was false is
narrower: nothing beside the label said the demo draws its mask from mulberry32 seeded by a value on
the page - the run seed on the inference path, a loop index on the benchmark path - so
"information-theoretic" read as a property of the run that had just happened. Disclosed instead, in
the form `SecureAggregator.__post_init__` already uses for its pairwise keys.

The `security_model` string is deliberately **unchanged**, and that is the half worth recording. It
is parsed in three places - `clientCompute.ts:302`, `:342`, and `security.py:48` - to select the
information-theoretic score branch and the quantum-advantage multiplier. Editing that sentence for
readability moves two displayed numbers with every gate green. Measured: `clientCompute.ts` carries
no diff, so no score moved. `tests/test_security_model_prose_is_not_a_silent_score_input.py` pins the
mapping rather than refactoring two languages' scorers onto an enum in the round whose own plan warns
that scoring changes are where numbers move by accident; seeded with the edit this round nearly made,
it fails.

**A hand-written count drifted for the third and fourth time.** `CI1`'s gate total, the prefix
legend, and then the workstream index - each corrected by someone fixing the previous one. The WS
index was the sharpest: Round 39 wrote *"the count above is now derived from the row IDs beside it,
so the two cannot disagree"* having derived only WS2's, leaving WS1 at 20 against a spec expanding to
29 and WS4 at 27 against 35, plus "all 346 rows" against 380 and "Three rows" two lines under the 6
that replaced it. `tests/test_checklist_ws_index.py` expands each spec and requires the count to
equal it and every named row to exist. **It found a further inconsistency on its first run** - WS2's
cell said 6 beside eight backticked IDs - which is the third gate in three rounds to fail
immediately on something nobody had counted.

**The sixth inert control, and the first one measured out of existence.** The "QCNN qubits" field did
not reach the trained circuit: the requested width fed the benchmark row and the untrained fallback
while `loadQcnnWeights` returned a fixed 8-wire file. Making it real required a second width to
exist, so telecom - which encodes 7 features on 8 wires - was trained at both. The padding wire is
**worth 0.079 macro F1** and two of eight classes are better without it; the per-class table is in
`references/qcnn-width-ablation.md` because a single macro number hides that. The refactor was proven
inert before the comparison was trusted, by reproducing the shipped model's `theta` bit for bit.

*Reopens if* a third width is trained, which would make "is 8 the peak" answerable rather than open.

**DESILO FHE: DECLINED, and the answer was available for thirty-nine rounds.** The owner's first orders asked
for it, one explicitly saying to check commercial usability at the vendor's licence page and
adopt an alternative if it failed. It appears nowhere in this repository, and neither did the verdict.
Fetched 2026-08-14: the DESILO FHE Library Binary Software License Agreement grants a
*"non-exclusive, non-transferable, royalty-free license to use the Software solely for Non-commercial
Use"*, and *"for any Commercial Use, you must obtain a separate license by contacting DESILO Inc."*
**That fails this project's standing constraint of commercially-usable OSS only**, so the absence was
correct and only the record was missing. *Reopens if* DESILO publishes commercial terms that do not
require a per-user negotiation.

**The other mandates that vanished without a decision.** Recorded here because `references/` is where
this project keeps what it declined, and an ask that stops appearing is indistinguishable from one
that was answered:

- **SHARK and RHOMBUS** (the owner's first order, as the GPU performance path alongside HEonGPU and PIGEON/hpmpc).
  Absent, undocumented. *Reopens if* either publishes a browser-reachable or CPU-reachable build,
  since neither helps a demo whose whole compute budget is a visitor's tab.
- **The `submodules/` populate mandate** (the owner's first seven orders). Reversed in practice when MPyC became a pip
  dependency in Round 17. *Reopens if* a dependency needs a source-level patch, which is the only
  thing a submodule buys over a pinned package.
- **Pause / Resume / Step to spec** (six consecutive orders, then never again). The buttons
  exist in `PipelineControls.tsx` and **no checklist row covers them** - the longest-standing
  coverage gap found this round, and the one most likely to hide a live defect, because a control
  that half-works looks like one that works.
- **`sequence-toolbox/SeQUeNCe`** - `docs/pqc-roadmap.md:59` says "GitHub reports the licence as
  NOASSERTION, so confirm before depending on it", and nothing depends on it, so the confirmation was
  never needed. *Reopens the moment anything imports it.*
- **The EU NIS Cooperation Group PQC roadmap** (`references/REFERENCES.md`) - the promise was
  "Next round: find the Cooperation Group publication itself", written in Round 33. **DEADLINE
  EXECUTED Round 42**: the primary source was loaded, its section 4 timeline is quoted in
  `docs/pqc-roadmap.md`, and the lead turned out to overstate that source twice. The reason it took
  nine rounds is recorded above and is now closed on both axes - `test_register_deadlines.py` reads
  every tracked markdown file under `docs/` and `references/`, and reads `Next round:` alongside
  `by **Round N**` and `BLOCKED UNTIL`.

**WebNN: still declined, and now with the condition it always needed.** `README.md` records the
measurement - probed by building and executing a $`2 \times 2`$ matmul, three cheaper checks having lied, then
left unused because ORT's WebNN provider cannot complete a session for the medical ResNet - and `CS8`
checks it. What it lacked was a reopening condition, exactly as WebGL did before Round 39. The
context moved this round (corrected 2026-11-05: the trial was planned and then disabled on 2026-03-27, so WebNN stays behind a flag, per blink-dev and chromestatus): Chrome 146 promoted WebNN to an **origin trial** and the W3C specification
reached **Candidate Recommendation in January 2026**, while it remains unavailable cross-browser.
Neither fact touches the reason for declining. *Reopens if* ONNX Runtime Web's WebNN execution
provider completes a session for the medical ResNet - a fact about the dependency, checked by running
the probe that already exists, not by re-reading the spec's maturity.

**Round 43: the condition was right and it is now stronger, because on the path where WebNN would
help it cannot be requested at all.** Read off the installed package, `onnxruntime-web` **1.27.0**
(pinned in `package-lock.json`; npm `latest` is still 1.27.0, so nothing newer is being declined):

- `dist/ort.wasm.js:3659` - `if (false) { registerBackend("webnn", wasmBackend2, 5); }`
- `dist/ort.webgpu.js:4466` - `if (true)  { registerBackend("webnn", wasmBackend2, 5); }`

and upstream's own error text, in the shipped bundle: *"WebNN EP requires either JSEP or WebGPU EP to
be enabled."* That is a structural dependency, not a build-flag accident.

`onnxInference.ts` imports `onnxruntime-web/webgpu` when a real adapter exists and
`onnxruntime-web/wasm` otherwise. **So on the no-adapter machine - exactly where WebNN would be the
useful fallback - no WebNN backend is registered and none can be requested.** `status.webnnAvailable`
reports a BROWSER capability the LOADED BUNDLE has no path to consume, and the comment calling the
provider "probed, not used" is understated: on that path it could not be used.

The condition therefore has two halves and **both must be false** before it reopens: (1) the EP still
requires JSEP or WebGPU, so the wasm path can never offer it; (2) on the webgpu path, where it IS
registered, it still could not complete a session for the medical ResNet when measured (162.7 s
against 5.1 s on wasm). Spec maturity - Chrome's origin trial, the W3C Candidate Recommendation of
January 2026 - is not part of this condition and never was.

**Also recorded, no defect measured, so no change made:** two ONNX Runtimes ship. `onnxruntime-web`
1.27.0 is pinned for this project's inference while `@huggingface/transformers` pulls its own nested
`onnxruntime-web@1.26.0-dev.20260416`. Nothing is broken by it; a real artifact with influence and no
record is the shape this project keeps finding, so it is written down rather than acted on.

## Round 41: every gate names a boundary and checks one side of it

Round 40 wrote five checks. **Each names a boundary and verifies one side of it**, and eight findings
fall out of that single fact - the row but not the prose beneath it, TypeScript but not Python, the
demo transport but not the backend, the deploy script's return but not its outgoing half. Each gate
file's own header cites four or five previous one-of-two-twins defects; each was then scoped to one
twin. The three-strikes rule for writing an invariant applies here at eight.

**Two were worse than stale.** `check:qcnn-metrics` could be switched off by a single comment: it
tested `!block.includes(metric)` over raw text, so deleting both `metric()` calls and leaving
`// TODO: restore qcnn_inference_ms and qcnn_qubits here` made it print OK with the metrics gone -
demonstrated with a negative control before the fix. And **Pause was dead in the full deployment**:
`events.py` had only `pipeline_pause`, emitted from inside the gate - semantically the effect, under
the browser's name for the request - so a paused backend run reached `"pausing"` and stayed there,
with Resume and Step disabled forever. Rows `OR7`/`OR8` assert exactly that behaviour and were walked
on the deployed page, which is client-only: the one transport where both events exist. They now say
which side each was verified on, which is the smallest form of the fix this whole round is about.

**The DAG was wrong for every use case on the backend.** `explainability` had no node on four flows,
`qkd_optimize` none on two, `telemetry_anomaly` none on satellite, while finance drew
`federated_training` that `standard_stages()` never runs. Demo mode agreed, so the
"diagram shows a stage the pipeline does not run" defect this file was written to fix was live the
whole time on the transport nobody looked at. `BACKEND_EXTRA` carries them, each labelled with the
deployment that lights it, because a node dim for a good reason and a node dim because the diagram is
wrong look identical.

**Writing the prose-count gate reproduced its own subject, twice.** The first version matched digits
and missed `at six` - one of the two instances it existed for - and its quoted-history exemption was
per LINE, so a live claim sharing a sentence with a quotation was exempted. Both are recorded in the
test rather than quietly fixed, because the pattern is the point: a gate covering one notation and
not the other is the same defect one level up.

**`\gitsha` could never name its own commit**, and that is a fact to state rather than a bug to fix:
it reads `HEAD` at generation time, which is the parent of the commit that ships the output. It was
four behind and asserting a row count three short of the tree. It now uses `git describe --dirty`, so
a working tree that differs from `HEAD` says so instead of naming a clean commit the numbers do not
describe. Separately, `report/build_data.py` rewrote four tracked files **on import** - an audit that
imported it to reuse one function modified the repository. Verified fixed by measurement: the md5 of
`report/generated` before and after an import is identical.

**A signed record named two backends that did not run.** The demo replaces the FHE/MPC selects with a
badge reading "node-seal CKKS + secret-sharing MPC", while the state kept the server defaults
`tenseal-cpu` and `mpyc-shamir` - read nowhere except the ML-DSA-signed payload, under a comment
claiming it records every selection that shaped the run. A signed record of the wrong thing is worse
than an unsigned one, because the signature is what invites a reader to trust it.

**Four areas were re-fact-checked and found sound**, recorded so the next round does not re-derive
them: OptiQKD's `+14-25%` is correctly attributed to AML-QKD (arXiv:2603.04192) with the v1 -> v2
downward revision noted and the repo's own retracted 48.8% marked as retracted; the QRNG reproduces
SP 800-90B section 4.4.1's worked example and gates on the continuous tests rather than SP 800-22;
`references/model-choice-vs-2026-practice.md` carries a dated re-check from 2026-08-13; and the BUSI
licence is genuinely unresolvable - an independent attempt this round reproduced exactly the
"a citation request is not a grant" conclusion `DATA_LICENSES.md` already states.

**A correction to Round 40's own register entry.** It said SHARK and RHOMBUS "appear nowhere". True
of the repository; `submodules/shark/` exists on the deploy box, untracked, along with nine other
trees against the two the repository declares. `.dockerignore` keeps them out of the image. The
sentence was written unqualified about a scope that had only been measured in one place - which is,
again, this round's subject.

## Round 42: four gates that enforce nothing in CI, and a number that is wrong

**The largest finding of the last four rounds is about the gates those rounds added.**
`docs/browser-verification-checklist.md` is gitignored by design - it must not be published - and
four tests read it: the prefix legend, the workstream index, `CI1`'s step numbering, and the prose
counts. Measured against a fresh `git archive` checkout, not argued: **all four SKIP**, and
`pytest -q` still prints PASS. Every clone, and every CI run, has been reporting green for eleven
tests that examined nothing.

Rounds 39, 40 and 41 each wrote one of those gates and verified it here, where the file exists. The
scope was measured on one machine. That is this project's most-repeated defect - a check whose
reported scope is wider than the scope it has - applied to its own enforcement.

**What was done, given the file cannot become public.** The four skip messages now say what is
unenforced rather than that a file is absent, and `scripts/ci_local.sh` gains gate 15: it fails when
the checklist is missing, and fails when the four gates skip *on this machine*. That does not make
them CI gates. It makes this machine the declared enforcement point and removes the one way it could
silently stop being one. **A local-only gate is worth having; a local-only gate that reads as a CI
gate is not, and that is what these were.**

Two consequences worth recording: `report/build_data.py`'s `\nchecklistrows` and `\nchecklistlines`
have the same input, so on any clone they are reused from the committed value rather than computed -
`\nchecklistlines` is currently 4,178 against 4,186 lines and nothing can catch it. And every row
this round added or repaired lives in a file no CI job can read.

**Round 43 correction to the sentence above.** Both numbers agreed again, because `c64dbfe`
regenerated the macros at the end of Round 42. The paragraph describing them was not updated, so this
file went on reporting a drift that its own round had closed - **the number was fixed and the
sentence about the number was left**, which is the same shape as everything else in this section,
committed inside the paragraph that names it.

**Round 45: and the correction ITSELF went stale, which is the third turn of the same screw.** That
sentence was written as "both numbers are now 4,240"; by Round 44 they were 4,244 and by Round 45
they are 4,256 across 407 rows. A correction that pins a literal to a growing quantity is a stale
sentence with a later date on it. The figures are therefore **removed from this paragraph rather than
updated**: `report/generated/macros.tex` holds the current values, `make report` regenerates them,
and prose that needs the count should say where it lives instead of copying it. The lesson this
section keeps re-learning is not "update the number" - it is "do not transcribe a number that has a
generator".

**A promise that outlived nine rounds, and the gate that could not see it.**
`references/REFERENCES.md` ended a metadata-only entry with *"Next round: find the Cooperation Group
publication itself before writing any of it down as a date."* (**DEADLINE EXECUTED Round 42** - the
quotation is history, and the stamp is what says so; without it this paragraph reads as a fifth
pending promise, which is the gate working.) It was written in **Round 33**. It was
still there in Round 42. Nothing malfunctioned: `test_register_deadlines.py` read one file,
`docs/deliverable-verification.md`, and two phrasings, `by **Round N**` and `BLOCKED UNTIL <date>`.
The promise was in another file, in a third phrasing. **The test's own docstring stated that hole**
- "someone can still write 'blocked until September' in prose and no gate will see it" - and stating
a hole is not covering it. This is the round's subject arriving inside the test written to stop
obligations from being forgotten.

Both axes are now widened. The file set is every **tracked** markdown file under `docs/` and
`references/`, defined by `git ls-files` so it is what a clone contains rather than what one machine
has - the same definition, for the same reason, that the checklist finding above turns on. The
phrasing set gains `Next round:` and `Reopens next round`, which are treated as **due on sight**: a
promise relative to a round it never names cannot be waited for, so the only ways to satisfy it are
to do the thing or to rewrite it as `by **Round N**`.

The phrasing match is **case-sensitive**, and that is its whole precision. These files are dense with
prose *about* future rounds that promises nothing - "so the next round does not re-derive", "one
caution for the next round", "instructions for the next round:". Measured before the regex was
written: the case-sensitive form matched 5 lines, all 5 genuine; the case-insensitive form added 3,
all 3 false. A gate that fires on commentary gets an exemption bolted onto it within two rounds, and
this project's tautology class is made of exemptions.

**Four promises were found and all four discharged**, none by deletion. They are listed as separate
items on purpose: the stamp discharges the item it sits in, so a section-wide stamp would exempt any
promise a later round writes into this section - the discharge has to be as narrow as the obligation.

- **The EU lead itself**, in `references/REFERENCES.md`. Done at the primary source this round.
  DEADLINE EXECUTED Round 42.
- **Its quotation in `docs/pqc-roadmap.md`**, which recorded the lead while replacing the "Verified
  absent" paragraph. DEADLINE EXECUTED Round 42.
- **Its entry in this register's own reopening list**, which named the hole precisely - "it carries
  no `by **Round N**` phrasing, so `test_register_deadlines.py` cannot see it" - and then waited for
  someone to act on the observation. DEADLINE EXECUTED Round 42.
- **`quantumSim.ts`'s wording fix**, promised as *"Reopens next round as a wording fix,
  unconditionally"* - and this one was the surprise. It had **already been kept, in Round 40**, and
  was still reading as pending two rounds later. A promise kept in a different shape than it was made
  is invisible to everyone except the person who kept it. DEADLINE EXECUTED Round 40, stamped this
  round with the round that actually did it, not the round that noticed.

**The gate broke on its own stamp, immediately.** Two of the four `DEADLINE EXECUTED Round <N>`
stamps landed near the 100-column margin, the wrap split `DEADLINE` from `EXECUTED`, and the gate
reported both items as pending while they read as discharged to any human. A marker that stops
matching when a paragraph is reflowed would have been "fixed" by unwrapping prose to satisfy a
parser. It now tolerates one line break between its words and refuses to span a blank line, so a
stamp cannot be assembled out of two different paragraphs. Both directions are pinned by a test.

**And the seed went on the side that was added**, which is the discipline this project keeps
relearning: a seeded `by **Round N**` in the register would have proved nothing, because that file
and that phrasing were already covered. The seed is a `Next round:` sentence in `references/`, both
new axes at once. Its first version was itself defective - it asserted a non-empty result, and went
green off a promise that was already in the file and not yet discharged, so it would have passed with
the seeding line deleted. It now diffs against the unseeded file.

**Round 41's defect, and it is mine.** `Orchestration.tsx` wrapped `RealDataScatter` in an
unconditional `<div className="card">` and the comment on the lines immediately above it said the
component *"renders null where no overlay ships, which covers the generic `demo` entry"*. It does.
The wrapper did not, so `/orchestration?usecase=demo` drew an **empty bordered box after every run**,
while `OR12` - written in the same commit - promised "It renders nothing for the generic `demo`
entry". The component's behaviour was checked and the wrapper's was not: this round's subject, one
level in, in code written during the round that named it.

The frame is now a `card` prop drawn after the component's own `return null`, because the caller
cannot answer the question - `demo` has no `REAL_2D_PATH` entry and even a mapped use case can fetch
a payload with no points, an answer that arrives in a `useEffect` after render. A call-site condition
would have been a second and weaker copy of a decision the component already makes.
`tests/test_a_frame_is_not_drawn_around_nothing.py` asserts the class, not the instance: no card in
`web/src` may contain a lone component that can `return null`.

**That gate caught nothing on its first run, and the reason was the comment explaining the fix.**
The comment quotes `<div className="card">`, the card regex matched inside it, and `.*?</div>` then
ran past the seeded defect twenty lines below. A source gate that does not blank comments is at its
blindest exactly where someone took the trouble to write down what went wrong - the QCNN gate was
defeated by one comment in an earlier round and was repaired the same way. Its second failure was in
the same family: the body slice was bounded by `// The genomics model`, a comment the blanking had
just removed, so the slice ran to end of file and the ordering assertion would have compared this
component's `return null` against a different component's frame.

**`QC20` could not be passed by anything, and was rewritten rather than reported FAIL again.** It
asked for "the five-seed spread reported beside any shipped QCNN figure". Two of the four shipped
circuits have no spread - `qcnn_telecom` states so outright, one run being 6 layers x 400 epochs, and
`qcnn_telecom_q7` inherits a single seed - and `grep spread web/src` finds the spread rendered on no
page for any of the four, so the browser half was unsatisfiable everywhere. **A row nothing can pass
is not a standard; it is a permanent FAIL, and a column of permanent FAILs is a column readers learn
to skip.** The row now asks for the property the spread was FOR - can a reader tell whether this
number is typical - which is satisfiable two honest ways: give the seed's position in a measured
spread, or say no spread was measured.

**And the gate for it failed its own negative control.** Written as a prose match over the phrasings
the cards use, it went GREEN when the disclosure was deleted from `qcnn_telecom_q7` - because that
card cross-references the MEDICAL card's spread, and a regex cannot tell a card's statement about
itself from its statement about a sibling. A card could satisfy a check about its own numbers by
mentioning somebody else's. The answer was the one this register keeps arriving at: an explicit
marker nobody writes by accident. `BLOCKED UNTIL`, `DEADLINE EXECUTED`, and now `**Seed position:**`
at the start of a line, on all four cards. **Both of this round's new gates were wrong on their first
run and both were caught by seeding rather than by reading them.**

**The accessibility sweep, ordered by whether a visitor is MISLED rather than inconvenienced.**

*Misled.* The private-inference agreement scatter told `agrees` from `argmax differs` by **fill
alone** - three rounds after the same sweep gave a second channel to `RealDataScatter`, the
histogram, the forecast lines and the benchmark bars. It is the chart where colour carries the most:
red means the ENCRYPTED path disagreed with plaintext, the one fact the chart exists to show. It was
missed because the charts were enumerated from memory, and the round's own plan had named that as the
likeliest way this item would ship a defect. `tests/test_chart_accessibility.py` now enumerates
SERIES from the source. The DAG had the same shape one level up: `.node-active` is a blue ring and
`.node-done` changes `border-color`, so "which stage is running" was **colour only** - and React Flow
renders it as a class on a text-free `<div>`, so it was unavailable in text as well. Both channels
added: `[running]` / `[done]` on the node label, and an `sr-only` ordered list built from the same
`retitle()` and `stateOf()` calls the nodes use, so it cannot describe a different graph. Agreement
printed as a bare **0.98** - a dimensionless decimal that reads as a score, a probability or a ratio,
where `UX5`'s own worked example is "agrees 98.3% of the time"; now a percentage, at one decimal,
because `toFixed(2)` on a fraction gave two significant figures and 0.9825 and 0.9849 both printed
0.98.

*Blocked rather than misled.* `RunMonitor`'s empty row had one cell where every other row has two, so
it announced as a row with a column missing. Six export buttons across two pages put their reason in
a `title` on a `disabled` control - and `disabled` removes a button from the tab order, so the reason
was reachable by hovering a mouse and by nothing else; one visible sentence now says it to everyone.
`/orchestration` had **no live region** while `/usecase/<id>` has had one since Round 39 - the page
whose whole subject is watching a pipeline advance was the page that did not announce it. And **2.4.1
was failing outright**: the sidebar's eleven links were the first eleven tab stops on every page, on
every navigation, with no way past. A skip link now targets `<main id="main" tabIndex={-1}>`, and the
`tabIndex` is the half that is easy to ship broken - without it the browser scrolls and leaves focus
on the link, so the block is skipped for the eye and not for the keyboard.

**Three criteria had no row at all** - 4.1.3 Status Messages, 1.3.1 Info and Relationships, 2.4.1
Bypass Blocks - and two of the three were failing when a row was finally written for them. That is
the same finding this file already recorded about scoping the accessibility list: *"a checklist that
names the criteria it will check is asserting that the rest cannot fail."* It named four, then seven,
and the criteria outside the list kept being the ones that failed.

**Two open items are now open by DECLARATION rather than by omission**, which is the only difference
that lets them be counted. **1.4.11 Non-text Contrast**: added as a bullet in Round 34, no
measurement recorded anywhere since, so nothing said it was outstanding - dated unmeasured as of
2026-08-15. **1.4.13 Content on Hover or Focus**: re-measured, and it has grown - **10** `<Tooltip>`
sites now, 3 in `BenchmarkPanel` and 7 in `VerificationChart`, still zero `trigger` props, zero
Escape handlers, zero keyboard paths. Recharts' default tooltip is neither dismissible nor
persistent, so closing it means a custom tooltip in every chart; that belongs to a round that chooses
it. **Heading levels skip** `h1` to `h3` on three pages because the app's convention is h1-for-page
and h3-for-card in the page files AND the components; half-fixing the page files would leave the
component headings skipping, so it is recorded with a date instead of rushed. None of the three
misleads a reader, which is why they are below the ones that do.

**And the standing UX bullet cannot be answered by `references/`, which nobody has said in nine
rounds of being asked.** Measured rather than asserted: a grep of all 16 markdown files for
`usability`, `accessibility`, `WCAG`, `human-computer`, `human factors`, `affordance`, `user
experience`, `HCI`, `cognitive load` and `eye-tracking` returns **zero** hits; widening to `interface
design`, `visualis/visualiz`, `readability`, `legibility` and `colour-blind` returns two, neither a
source; all 15 bundled PDFs are quantum, cryptography or business-of-quantum papers. There is no HCI
source in the reference set at all. [2026-11-08: the counts have moved (20 markdown files, 7 PDFs tracked plus 4 local); the finding has not, and `references/REFERENCES.md` holds the re-measurement.] So the UX rows rest on the **WCAG 2.2 criteria themselves** and
on the checklist's own measurement procedures, and `references/REFERENCES.md` now says so. It is
deliberately NOT resolved by adding one HCI citation to make the sentence true, because a citation no
row derives from is the decoration-condition failure `QC16` exists to name.

**The accessibility fix shipped a blank chart, and only the deployed page said so.** Adding
`shape="circle"` / `shape="cross"` to the agreement scatter moved recharts off its default renderer
onto `<Symbols>`, whose `size` is an **animated** prop. With animation left on, all 30 symbols sat in
the DOM, correctly positioned, rendering `d="M0,0"`: a legend naming two shapes above an **empty plot
area**, which is worse than the colour-only version it replaced. `RealDataScatter` in the same file
has carried `shape` AND `isAnimationActive={false}` together since Round 34; half of that pattern was
copied - the half the checklist row named.

Every gate was green. They read the source, found the `shape` prop they asked for, and have no way to
see a path of length zero. The pairing is now its own invariant, which is what "write the invariant
at the boundary" means when the boundary is between a prop being PRESENT and it having an EFFECT.
**This is the third gate this round that was wrong on its first run**, and the only one of the three
that no seeding would have caught, because the seed and the subject were both in the source and the
defect was in the render. `bash scripts/ci_local.sh` cannot replace opening the page.

**Two findings from the Chrome pass that are NOT this round's subject**, recorded with conditions so
they cannot become permanent residents:

- **Switching use case after a run leaves the previous run's model in the DAG caption.** Measured
  2026-08-15 on the deployed site: run `finance_aml`, switch the selector to `demo`, and the QHE/FHE
  node still reads `(finance_aml.gbm on wasm)`. A fresh load with `demo` selected reads
  `Private Inference`, so the caption is correct until a run has happened and stale afterwards. It is
  this round's own class - a caption naming something other than what ran - and it is left for a
  round that can change the run-state lifecycle rather than bolted on at the end of this one.
  **Resolve or condition by **Round 44**. DEADLINE EXECUTED Round 43** - and the discharge was
  written a round before the stamp. Round 43 rewrote `usePipelineRun.ts`'s `[usecase]` effect to
  call `reset()` and to cancel the in-flight run, and verified it on the deployed site across four
  surfaces: the DAG caption went from `(finance_aml.gbm on wasm)` to `Private Inference`, the badge
  from `done` to `idle`, the exports from enabled to disabled, and the agreement card from present
  to absent. The work was done and the sentence describing it still read as pending, which is the
  same shape as the count sentence two sections up.
- **`/orchestration?usecase=demo` ignores the query parameter** and renders `finance_aml`. Nothing
  links to that form, so nobody has hit it, but a URL that names a use case and shows a different one
  is a link that lies. **Resolve or condition by **Round 44**. CONDITIONED Round 44, by **Round 46**.
  DEADLINE EXECUTED Round 45.** Round 44 spent its length on the rate fields and the two defects
  behind them, and this is a separate surface: `Orchestration.tsx` held the use case in `useState`
  and never read `useSearchParams`, so resolving it meant deciding what an unknown or misspelled
  value does - fall back visibly, or refuse - and that is a UX decision rather than a one-line read.

  **Round 45 resolved it, and the reason it did rather than re-dating it a third time is worth
  recording.** This item was written "resolve **or condition**", was conditioned in Round 44, and
  said so in its own text - and it would still have gone red the moment `## Round 45` was written,
  because the gate accepts only a `DEADLINE EXECUTED` stamp. That is deliberate: the gate's own seed
  says the conditioning-sentence exemption "is exactly the bug this test was rewritten to remove",
  since otherwise "conditioned" is an unbounded deferral device, which is how one sentence in
  `references/REFERENCES.md` reached its ninth round. **The gate was right and the register was
  wrong.** An item on its third date with a one-line read behind it is not a scheduling problem.

  What shipped: `usecaseFromQuery()` validates `?usecase=` against the canonical `USECASES` list;
  a known id is selected, an unknown one falls back to `finance_aml` **and the page names the
  rejected value** ("There is no use case called X. Showing Y instead"). Read once as the initial
  value, so a visitor changing the selector is not reverted by a stale query string. Silence would
  have reproduced the original behaviour with intent added, which is why the notice is the half that
  makes it a fix. Guarded by
  `tests/test_a_page_renders_what_the_path_it_runs_produces.py::test_a_url_that_names_a_use_case_shows_it_or_says_why_not`,
  which asserts all three of: the parameter is read, it is validated against `USECASES`, and a
  rejection is reported.

**A stated limit on this round's keyboard verification.** The browser harness could not deliver
synthetic `Tab` or `Enter` to the page - focus did not move off the element it started on - so the
skip link's tab-order behaviour was NOT verified by walking it. What WAS verified on the deployed
site: it is the first focusable element in the document (`querySelector` of all focusables returns
it), it becomes visible on focus (`left` goes from `-9999px` to `0px` with a real bounding box), and
activating it moves focus to `<main id="main" tabIndex={-1}>` rather than only scrolling - checked by
reading `document.activeElement` after activation. The unverified step is that a physical Tab reaches
it first, which its position as first focusable establishes structurally but not empirically. Said
here rather than reported as a clean keyboard walk, because an over-broad browser assertion that
reported a false FAIL is already in `docs/verification-log.md` as this project's own warning.

## Round 43: the licence column truncated the caveat, and the record stopped being kept

**The published deliverable overclaimed by truncation.** `report/build_data.py` rendered the Data
licence column as `esc(s.dataset.licence.split(";")[0][:22])` - two truncations in one expression,
both cutting from the end. Of the **seven** licences that reach the report, **four are altered and
three lose their qualifier**:

    CC-BY-4.0 asserted by MedMNIST; the upstream BUSI grant is NOT verifiable  ->  "CC-BY-4.0 asserted by "
    per-score; EMBL-EBI Terms of Use by default                                ->  "per-score"
    provider's own pages state conflicting terms                               ->  "provider's own pages s"

"CC-BY-4.0 asserted by " tells a reader the corpus is CC-BY-4.0; the sentence exists to say the
upstream grant behind that assertion is not verifiable. **Truncation is biased toward overclaiming,
because a caveat comes last.** The licences now print whole in their own table and the models table
names the corpus. The gate asserts no rendered cell is a **proper prefix** of a source licence, which
catches `split(";")` and `[:22]` with one predicate - a length check would have caught the second and
sailed past the first.

**An earlier draft of this round's plan said "6 of 11 altered, 5 losing a qualifier".** Four of the
eleven `Dataset` objects in `registry.py` are attached to no `ModelSpec` and never reach the table.
An overstatement of a defect about overstatement, caught by counting rather than trusting the count.

**The record stopped being kept.** `docs/verification-log.md` ended at Round 38; Rounds 39-42 have no
entry, the third instance of a gap that file already documents twice. It now carries a **pointer**,
not four reconstructed entries - the measurements exist in this file's own per-round sections, and a
reconstruction presented as a record is worse than an absent record, because the absence is visible
and the imitation is not.

**Three claims this audit made about itself were wrong**, and correcting them is the point:

- **`RI9` was not outstanding.** Its five-way table is transcribed at `verification-log.md:434-444`.
  Grepping that file for `RI9` returns zero hits because the measurement sits under its own heading
  and does not name the row. **A search for the label is not a search for the thing.** Only the
  smuggled-well-formed-key case remains, conditioned `by **Round 45**`. **DEADLINE EXECUTED Round
  45** - run as a bad re-vendor (truncate to 770 vectors, recompute the SHA so the hash gate passes)
  and the count assertion caught it, exit 1. Full output and the scope limit are recorded with the
  RI9 item later in this file.
- **`PF7` was not violated.** 84.35 + 506.69 does not reconstruct 1,269 because 1,269 is
  `encrypted_tier_measured_ms`, the whole tier, while `fhe_encrypted_student_ms` is 579. The identity
  holds by construction in `clientFHE.ts`. The real defect is one sentence calling 1,269 "the whole
  encrypted student" and then naming 579 as that field - two names for one quantity.
- **The finance agreement pair was already past tense** at both sites. What it lacked was a round
  anchor, so `0.947` read as current where `models/metrics.json` says `0.982943`. Both now say
  Round 24 and name the current value.

**A use-case change cleared one field of the run.** `usePipelineRun.ts` carried the rule - "anything
keyed to the use case has to be reset when the use case changes" - and implemented `publishedModel`.
The nine fields a run writes survived, so switching use case after a run left the previous model in
the DAG caption, its events under the new use case's export filename, and its agreement chart under
the new selection. `reset()` was itself incomplete at seven of nine.

**The QCNN width control now offers only widths that ship, and training one revealed two more
things.** 7 wires is impossible for finance and medical - both encode 8 features and the trainer
refuses a narrower run - so the spare-wire question runs the other way, 8 to 9. The trainer wrote
`models/qcnn_<usecase>` at every width, so the reproduce command recorded in `qcnn_telecom_q7` would
have **destroyed the 8-wire artifact**; the output path is now a function of the width. And **the
width result reverses at five seeds**: seed 0 says +0.099 (finance) and +0.081 (medical) for the
wider circuit, the median says -0.034 and -0.035. The sign flips on both, for the reason Round 42
recorded - medical's seed 0 is the worst of five at 8 wires.

**The WebNN condition is stronger than it was written.** In the installed `onnxruntime-web` 1.27.0,
`ort.wasm.js:3659` has `if (false) { registerBackend("webnn", ...) }` against `ort.webgpu.js:4466`'s
`if (true)`, and the bundle carries upstream's own *"WebNN EP requires either JSEP or WebGPU EP to be
enabled."* On the no-adapter path - exactly where WebNN would help - it cannot be requested at all.


**`docs/deployment.md` had zero inbound links** while being the only document carrying the demo's
port-collision workaround, and the technical report had no `make` target. Both fixed, and the orphan
question is now asked of `docs/` and `report/` - the same question `test_model_artifact_inventory.py`
asks of `references/`, whose scope was one folder.

**Fact-check, 2026-08-15.** 55 agents, six lanes, refuted-by-default: **6 claims survived, 42 were
refuted, 61 negatives recorded.** The Federal Register API returns `"count":0` for post-quantum
cryptography since 2026-08-01; arXiv cs.CR's newest is 2608.13465 (2026-08-13) and IACR 2026/1645 is
404, so **2026-08-14 and 2026-08-15 are structurally empty** - a sweep of those days is a sweep of an
empty set. One correction against our own interest: NIST CSRC has **two** August 2026 items, not one;
the added item is a sector CSF profile, so the conclusion holds and the word "only" was wrong.

**Where this round shipped its own defect.** Three, all caught by running rather than reading:

- The licence gate's scope was `models.tex`; when the licences moved to `licences.tex` **as part of
  the fix**, it went red on all seven and reported correct output as broken.
- The seed-position gate enumerated `qcnn_*/README.md`, so a new artifact with **no card at all**
  satisfied "every card documents its seed". It now enumerates `weights.json`.
- The new `PM5` row collided with an existing `PM5`, and `report/build_data.py::_count_rows` refused
  to build - the duplicate-ID guard a previous round added, catching this round's row on the first
  rebuild after it was written. Renamed `PM6`. **The guard was worth more than the care that skipped
  it**, which is the argument for having it.

## Round 44: the fix changed one language, and the field it emptied is still being read

**Round 42's own fix did both things it was written to prevent, and its guard caught neither.**

**It changed TypeScript only.** `src/qsh/qkd/sdn_controller.py` went on budgeting a bit COUNT against
`eskr` and accumulating granted BITS into `expected_consumption`, both documented `#: bit/s` - the
exact operation Round 42 removed from the browser. The guard written alongside,
`test_sdn_fields_carry_the_dimension_the_spec_says.py`, asserted the bit-denominated ledger against
the TS file and read the PY file **only for the unit comment**. That file is the dimensional
reference the gate cites when judging the browser, so the reference was the thing that was wrong.

**And emptying `eskr` broke its reader, silently.** `stored_key_count` still computed
`(link?.eskr ?? 0) / 352`, so the GS QKD 014 table advertised a key management entity holding
**exactly zero keys, on every run, for two rounds**. `null ?? 0` is 0; nothing raised, nothing
logged, no test failed. `tests/test_sdn_qkd.py` does assert `stored_key_count > 0` - against the
**Python** `KeyManagementEntity`, a different implementation that was never changed. **Round 43
walked this exact panel**, recorded the `n/a` and the `1,436 bit` beside it, and did not record the
`0` between them. Reading a panel for the thing you changed is not reading the panel.

**The rate fields now carry what their names promise.** The gap between a per-pulse key rate and
bit/s was exactly one scalar, and it is not measurable here: a source repetition rate is a property
of a transmitter, stated in a paper's experimental section rather than derived from one. So it is an
explicit operator input - `source_rate_hz`, defaulting to the 100 MHz of arXiv:2607.24118v1 (CC BY
4.0, no journal DOI), now promoted into `references/REFERENCES.md` because a shipped default may not
rest on a code comment. Two keys, not one: on the satellite page that clock is the anchor's own
measured configuration, and on fibre it is the same number carried to different apparatus. One key
could carry only one of those sentences.

**`eskr` has no storage in either language.** It is `linkEskr()` in the browser and a read-only
property in Python, so `allocate()` cannot decrement it - a field that does not exist cannot be
spent. A comment asking nobody to spend a rate is weaker than removing the thing to be spent.

**Round 42's stated conclusion was broader than its evidence**, and this is the correction rather
than a reversal. It surveyed three libraries and rejected them on three DIFFERENT grounds -
per-pulse, GPL licence before the physics was examined, "would still require asserting a clock" -
then generalised to *"No library supplies a repetition rate because none can."* Round 44's sweep
found that **SeQUeNCe does model a source clock**, with a default of $`8 \times 10^{7}`$ Hz. A default is not a
measurement, so the operative conclusion survives; the sentence did not. The narrow claim is that a
repetition rate is an INPUT to key-rate analysis, which is the argument for asking openly.

**Two things that must not be written**, recorded because the research pass had to correct them
before they entered a document: *"QuTiP's time axis is dimensionless"* is false - setting hbar = 1
identifies energy with inverse time rather than removing the unit, and qutip-qip documents hardware
parameters in GHz, making that axis nanoseconds. The defensible statement is that qutip core exposes
no source-clock, repetition-rate, channel or link-budget abstraction. And *"Boaron et al. reach
6.5 bit/s over 421 km"* couples the wrong rate to the wrong distance: 6.5 bps is at **405 km**, and
the 421.1 km row is **0.25 bps**. A 26x error in a reference point is this project's own defect class.

**An uncited number was removed rather than promoted.** *"2.5 GHz in the 64 Mbps fibre
demonstration"* had a single occurrence in `clientSdnController.ts`, no source anywhere in the
repository, and was doing argumentative work inside the rationale for not computing a rate at all.

**The deadline gate was blind to its own line wrap.** `by\n**Round 45**` at `:1992` was invisible to
`_DEADLINE`, which required a literal space - while `_EXECUTED`, twelve lines away in the same file,
had been made wrap-tolerant in Round 42 for exactly this reason. All three markers now share `_WRAP`.
The lesson was learned on one regex and not carried to its sibling.

**Where this round shipped its own defect.** The research sweep, reading the live tree, found that
`src/qsh/orchestration/stages.py` put a per-pulse fraction into a metric named `skr` - **after** I had
fixed that collision in the browser and written a commit message about Round 42 having changed one
language. Three Python sites renamed together. The gate that asserts the emptied fields are nullable
also fired on my own change, and its premise was restated rather than deleted; its module docstring
said the same stale thing and was corrected in the same edit.

**Verified on the deployed site**, which no source gate can do: `skr_per_pulse` 0.00958 x
`source_rate_hz` $`10^{8}`$ = `skr_bit_s` 957,659; `channel_time_s` 0.002 = 200,000 / $`10^{8}`$;
$`957{,}659 \times 0.002`$ = 1915 = `secure_key_bits`; panel `skr` 958,000 and `eskr` 718,500 =
958,000 - 479 bits / 0.002 s; `key budget` 1,436 bit; **`stored_key_count` 4 = floor(1436/352)**,
restored from a permanent 0. No NaN, no Infinity.

## Round 45: the number got a unit, and the unit made it wrong in public

Round 44 gave the secret-key rate a genuine bit/s and put ~958 kbit/s on the public demo. It did not
ask whether the per-pulse fraction underneath was the quantity the page said it was. It was not.


### The rate was not the bound the page named, and the gap was 4.07x

`web/src/lib/quantumSim.ts` computed $`1 - h_2(q) - f\,h_2(q)`$ on the **observed** QBER - the
non-decoy GLLP form - while seven surfaces called it a decoy-state bound. `taggedFraction()` had
existed since Round 29, was called exactly once, and its only consumers were a display string and a
warning: the decoy estimate was computed, printed beside the rate, and never fed it.

The gap was not a coefficient. Two departures from physics rode along, and **both were stronger than
a decoy bound rather than approximations of one**, so the label named a technique that would have
*lowered* the figure:

- `nSift` used the transmittance $`\eta`$ as the per-pulse detection probability. For a weak coherent
  source that is $`1 - e^{-\eta\mu}`$, so using $`\eta`$ asserts $`\mu \approx 1`$ photon/pulse. Real
  decoy systems run $`\mu \approx 0.4`$-$`0.5`$.
- every sifted bit was credited as single-photon, $`p_1 = 1`$.

Measured at the demo's own operating point, 50 km on the shipped fibre defaults, against this
repository's own `src/qsh/qkd/bb84.py::_decoy_secure_fraction`:

| model | bit/pulse | bit/s at 100 MHz |
|---|---|---|
| displayed before | 0.009434 | 943,371 (958,000 live, seed-dependent) |
| two-intensity decoy, Ma et al. 2005 | **0.002355** | **235,479** |
| non-decoy GLLP counterfactual | 0.000000 | 0 |

`bb84()` now calls `decoySecureFraction()`, a transcription of the Python function rather than a
re-derivation - the repository already owned this algebra twice, and a third unchecked copy is the
recurring defect here, not a safeguard. Detections come from the gain
$`Q_\mu = Y_0 + 1 - e^{-\eta\mu}`$, which halves the sifted count at the defaults; that is the
correction, not a regression, since the old figure counted one detection per transmitted photon.

**The external check.** Yuan et al., *IEEE/OSA J. Lightwave Technol.* **36**, 3427 (2018): the T12
protocol gives over 1 Mb/s at 1 GHz across 50 km of fibre, $`>0.001`$ bit/pulse, and the same paper
says T12 sifts about twice as efficiently as the standard BB84 modelled here. The old display was
~9.6x a real deployed link. The new one is ~2.4x it, which the optimistic detector efficiency (0.25)
and the asymptotic treatment account for. Cited, not bundled: its arXiv licence grants nothing.

**The bound is no longer seed-dependent.** It takes the intrinsic error rate, so it is a property of
the channel; the measured QBER still varies. Five seeds previously produced five different "bounds",
0.008992 to 0.009577, which is why the public figure moved between page loads.

**The counterfactual is zero, not merely smaller.** At $`\mu = 0.5`$ the tagged fraction is 7.26, so
no detection can be certified single-photon - without decoy states this link yields nothing at all.

**E91 was left alone, because GLLP on the observed QBER is correct there.** Its defect was the label:
the secret-key-rate row was emitted OUTSIDE the protocol branch three lines above it, so the E91 page
attributed its rate to decoy states - a countermeasure for the multi-photon pulses of an attenuated
laser, which entanglement-based QKD does not have. One shared `isE91` constant now feeds both rows.

### The first numeric cross-language gate, and why it had to be new

Every existing cross-language QKD check is **textual**: one greps the Python file for a unit comment,
and `web/scripts/check_qkd.mjs` deliberately asserts only plumbing and identities inside TypeScript,
because a mirror written in TypeScript would copy a TypeScript bug. Both are right about what they
do. Neither can see that two languages compute different physics.
`tests/test_the_browser_computes_the_bound_the_page_names.py` executes the browser through esbuild +
node and compares against the Python function evaluated live.

**Its first version asserted the wrong direction and the model corrected it.** It required the
non-decoy counterfactual to be LARGER, reasoning that the browser's old number was larger and was
therefore the non-decoy one. It was neither: crediting $`p_1 = 1`$ is an unbounded estimate above
both. Recorded in the test rather than quietly swapped - mistaking "the number that was displayed"
for "the number without the certification" is how this survived seven surfaces.

### Three defects Round 44 shipped, all the same shape

- **`/validations` rendered a blank cell on the public demo.** The client branch of `demoQkd` still
  returned `skr` while the page read `skr_per_pulse`, and the demo builds `CLIENT_ONLY`, so that
  branch is the only one it executes. Three producers and the reader were renamed; the one that ships
  was not. `SW3` could not catch it - an `undefined` React child renders as nothing, not as the token
  `undefined`. The comment above the broken line still called the rename "conditioned rather than
  done here", a sentence falsified in the same commit that broke the page.
- **Two rendered strings promised a "Source rate control in the Parameters panel" that did not
  exist.** Six INERT controls had been found here by then (seven since: `qrng_eps_log2`) - rendered, read by nothing. This was the inverse
  and worse: a visitor could not even go and look. The control now exists, one per channel
  (`qkd_source_rate_mhz`, `sat_source_rate_mhz`), separate for the same reason `qkd_distance_km` and
  `sat_distance_km` are.
- **`satellite_comms/__init__.py`** wrote a per-pulse fraction into `ctx.metrics["skr"]` three lines
  below its own comment saying that renaming one write and not the other is the asymmetry Round 44
  had just found. It repeated it under its own warning.

### A gate that failed on the change that introduced it

`test_every_rendered_control_is_read_somewhere` asserts the inert direction, which nothing had ever
checked. The first `sourceRateHz` took a config object and a KEY NAME and read `config?.[key]`
internally, so both controls added this round were read at runtime and invisible to static analysis -
and the new gate reported both as inert. It was right about what it could see. The call sites now
pass `config?.qkd_source_rate_mhz` directly.

### Every deadline due was discharged, and one was on its third date

- **`/orchestration?usecase=`** now reads, validates against the canonical list, and **names a
  rejected value**. Silence would have reproduced the original behaviour with intent added. The item
  said "resolve **or condition**", was conditioned in Round 44, and would still have gone red the
  moment `## Round 45` was written - the gate accepts only a `DEADLINE EXECUTED` stamp, by design,
  because otherwise "conditioned" is an unbounded deferral device. **The gate was right and the
  register was wrong.**
- **`_DEADLINE` was blind to a bold span. DEADLINE EXECUTED Round 45**, and this bullet is why the
  marker is now emphasis-aware rather than adjacency-based: **the gate fired on this sentence**.
  Quoting the pattern it had just fixed put two live `by Round 45**` matches inside a narrative
  item, indistinguishable from an obligation, and both would have gone red the moment `## Round 46`
  was written. Round 46 made the marker case-sensitive, which excludes narrative without excluding
  this. `references/qcnn-width-ablation.md:127` writes
  `**Re-run it by Round 45**`, so the literal text is `by Round 45**` with no `**` before `Round`.
  That file returned **zero** matches at every value of `now` while carrying an obligation due this
  round. Round 44 taught the marker to tolerate a line wrap and never asked what else could sit
  between the words. The closing `**` stays required, measured rather than assumed: dropping it too
  sweeps in four narrative sentences that are not obligations. `_EXECUTED` and `_BLOCKED_UNTIL`
  contain no asterisk and cannot be hidden this way - stated rather than left silent, because "fixed
  one regex of a sibling set" is the defect being repaired.
- **Telecom's pad wire, re-run at five seeds, and it behaves unlike the other two.** Seed 0
  reproduced the card's 0.8098 exactly. The five-seed median gap is **+0.0786** against seed 0's
  **+0.0786** - identical to four decimals, because seed 0 is the median draw for both widths.
  Finance went +0.099 to -0.034 and medical +0.081 to -0.035; this one did not move. It still does
  not separate the widths: the ranges overlap and the best single result in the whole experiment is a
  **seven**-wire draw, 0.8616, above all five 8-wire runs.
  **SUPERSEDED IN ROUND 47, AND THE SIGN FLIPPED.** Every figure in this bullet was measured on the
  hardware-efficient ansatz Round 46 replaced, through a readout Round 47 found was binning the class
  index over a wire pooling had discarded. On the READOUT-CORRECTED circuit, same seed and same
  command, telecom was **0.500452 at 7 wires against 0.458324 at 8** - the narrower one led by
  0.042128. **Those two figures are THEMSELVES SUPERSEDED by the continuation section below; the
  reversal is not.** Current, read from `models/qcnn_telecom_q7/weights.json` and
  `models/qcnn_telecom/weights.json` after the analytically dead parameters were made live:
  **0.541894 at 7 wires against 0.510963 at 8 - the narrower one still leads, by 0.030931**, a margin
  that NARROWED by 0.011197 rather than opening. The five-seed spread was not re-run, so both sides
  of the reversal are single-seed. `0.8098`, `+0.0786`, `0.8616`, `0.500452`, `0.458324` and
  `0.042128` are all retained as what was measured then and must not be quoted as current; see the
  Round 47 section and `references/qcnn-width-ablation.md`.
- **RI9's smuggled well-formed key**, run as a bad re-vendor. Full output with the RI9 item above.

### `references/` PDFs: adjudicated per file, and the old rule was inverted

`.gitignore` excluded on **size** and one copyright call, never on licence, and the outcome was an
inversion - the two most permissively licensed papers in the project, both CC BY 4.0, were dropped
for being ~17 MB each while a CC BY-NC-ND camera-ready shipped to every clone. Seven kept, four
removed, each verified at primary source. Full table in `DATA_LICENSES.md` section 8, which is also
where the file gained a **fourth preamble bucket**: its taxonomy had three and none covered "a
third-party document redistributed verbatim", so 14.5 MB - about 45% of everything tracked - had
never been in scope for the file that owns licence findings.

**The trap worth recording.** arXiv's Atom API (`export.arxiv.org/api/query`) carries no licence
field at all and reports "not present" even for a CC0 paper. An adjudication run through it reads the
entire corpus as unlicensed. OAI-PMH returns a real `<license>` element; three of the seven kept
papers are kept because that distinction was checked.

### Mathematical notation: GitHub markdown math, adopted where it is safe

Two things are not converted: `F0.5` stays bare at every site, and a quotation stays byte-exact. Display equations use `$$...$$` and inline uses `` $`...`$ `` - the code-span form, which degrades to
visible backticks in a non-rendering viewer and cannot be captured by a stray `$`. GitHub documents
four delimiter forms and no per-surface difference between them.

**The currency risk was measured, not assumed.** `README.md` and `docs/verification-log.md` use `$`
for dollar amounts. GitHub's server-rendered HTML for `main` contains both as literal text with zero
math markers, against positive controls that do show them - so those lines are safe as *observed
output*, not as derived from a rule. The widely repeated tokenizer heuristic ("the closing `$` must
not be followed by a digit") is **NOT FOUND** in any GitHub primary source, and `github/cmark-gfm`
contains no math extension at all, so there is no specification to cite.

**This paragraph cited line numbers and both had drifted.** It named `docs/verification-log.md:531`,
which carries no `$` at all; the dollar amounts had moved to `:543` and `:545` by Round 49 and to
`:552` and `:554` by Round 50, twice in two rounds, because every insertion above them moves them
again. So the evidence for a claim about `$` was a line containing no `$`, and the re-scan condition
pointed at the wrong place.

Corrected Round 50 by citing the CONTENT instead of the line: the risky configuration is a line
carrying **two `$` on one line**. Find them with `grep -nP '\$[^$]*\$'` rather than by line number.
There is exactly one such CURRENCY line in each file - the PQC market sentence in `README.md` and the
market-spread sentence in `docs/verification-log.md`. Re-scan when either is edited. [Round 58,
2026-10-24: both sentences were removed, and so were the figures this paragraph quoted from them - the
project's public material carries no market-size figures - so neither file has a currency line now.]

**That grep also matches deliberate math, and saying "exactly one per file" without qualifying it was
wrong when first written here.** `docs/verification-log.md` returns two hits: the currency sentence,
and the QSDC secrecy-capacity inline converted in this same round, which is a `` $`...`$ `` code span
and is *supposed* to carry two `$`. The two cases are told apart by the backticks, not by the count.
A reader running the grep will see both, so the distinction belongs here rather than being discovered
as a surprise - which is how the line-number pointer failed in the first place.

A line number is a pointer into a file that changes; the sentence is a pointer into a file's meaning,
which is what the claim is actually about.

**THE REMAINING BACKLOG IS MUCH SMALLER THAN THE COUNT SUGGESTS, measured Round 54.** A grep for
backticked `x = y` across `README.md`, `docs/` and `references/` returns 325 hits, and earlier audits
put "~46 formulas remaining". Sampled, almost all of them are CODE rather than mathematics -
`use_bootstrap=True`, `shape="circle"`, `on_logit=True`, `auroc=null`, `d="M0,0"`, `now = 45`. In this
file, 31 hits contained **three** genuine physics quantities, and two of those were already converted.

So the honest statement is that the conversion is largely DONE for the things the house style is
about, and the residual count is an artefact of a pattern that cannot tell `p_1 = 1` from
`hm_source=Author-reported`. Converting by count would turn config keys into mathematics, which is
worse than leaving them.

**AND THAT MEASUREMENT WAS TAKEN WITH A PROBE THAT COULD NOT SEE THE REMAINING CASES. Round 55.**
The Round 54 sweep greps for **backticked** `x = y`. Bare prose mathematics has no backticks, so it
is invisible to that pattern by construction, and "largely DONE" was concluded from a search that
could only ever return the already-marked-up cases. This is the mechanism-versus-outcome shape again:
the probe measured a proxy for the property rather than the property.

Re-run with an outcome-shaped probe - scan for Greek-letter names, entropy and ratio expressions
OUTSIDE code fences and outside `$...$` - it finds bare sites the backtick grep cannot: `mu = 0.5 /
nu = 0.1` at :2402 (whose converted twin sits in `verification-log.md`), `R/eta ~ 0.11` at :3937
three lines from its own $`R/\eta`$, `q = 1/2` at :3141 on the line after a converted $`q = 1/2`$,
and `(g = 2.57)` in `REFERENCES.md` three lines under its own `$$` definition. All four converted.

The "do not blanket-convert" list below still stands and grew: `mu`, `nu` and `eta` at :2627 are
real Python parameter names in `decoy_reference.py`, :3929 is sigma-as-a-unit, :2618 is a table
header, and :3939 and :2360 are verbatim quotations. Four sites converted by hand, five deliberately
left.

**A bulk edit here damaged four already-correct sites before it was caught.** Replacing
`` `p_1 = 1` `` with `` $`p_1 = 1`$ `` double-wrapped the sites that already had the delimiters,
producing `` $$`p_1 = 1`$$ `` - a DISPLAY-math delimiter around a code span, which renders wrong.
Caught by reading the result rather than the diff stat, reverted, and recorded because "convert every
match" is exactly the shape of instruction that produces it.

**Ported, not derived.** `report/technical-report.tex` already typesets five of these correctly; the
QSDC secrecy capacity existed as **three** ASCII restatements across three files against one correct
display equation, so that is where the conversion started.

### JupyterLite / marimo / pyvista-wasm: declined, with a reopening condition

Decisive, and not a matter of taste: **the crypto stack does not exist in Pyodide.** Re-verified
2026-08-22 against the authoritative `pyodide-lock.json` for **314.0.5 (2026-08-15)**: **356**
packages, of which `tenseal`, `openfhe`, `seal`, `concrete*`, `onnxruntime` and `onnx` are **all
absent**, and the only crypto present is `cryptography`, `pycryptodome` and `pynacl`. Checked at PyPI,
none of TenSEAL 0.3.17, openfhe 1.5.1, concrete-ml 1.9.0 or onnxruntime 1.29.0 has **ever** published
an emscripten wheel, and no issue requesting one exists in `pyodide/pyodide` or
`pyodide/pyodide-recipes`. A notebook that runs this project's actual pipeline is **not
implementable**, not merely inadvisable - it could only narrate the pipeline or re-implement it, and
two implementations of one thing is this project's named defect class.

**Re-verified 2026-12-04.** Against `pyodide-lock.json` for **314.0.8 (2026-11-13)**, the newest stable release: **357** packages (Python 3.14.2), and `tenseal`, `openfhe`, `seal`, `concrete*`, `onnxruntime` and `onnx` are still all absent, as are `pyvista` and `vtk`. At PyPI, no release of TenSEAL (now 0.3.18), openfhe (1.6.1.0.24.4), concrete-ml (1.9.0) or onnxruntime (1.32.0) has ever carried an emscripten, Pyodide or wasm32 wheel. `pyvista-wasm` is at 0.17.0 (2026-11-14), JupyterLite's 0.9.0 is in beta (b3, 2026-12-01) and marimo is at 0.26.1 (2026-12-03). The decision stands. The walkthrough pins Pyodide v314.0.0; the patch releases to 314.0.8 are a separate update.

Two further blockers. Both tools fetch their runtime from the **jsDelivr CDN** by default, which
breaks the no-third-party-origin claim the demo rests on - **but not equally, and lumping them
together was imprecise.** JupyterLite supports self-hosting through `pyodideUrl` in
`jupyter-lite.json`, the `JUPYTERLITE_PYODIDE_URL` environment variable, and
`jupyter lite build --pyodide <local tarball>`. marimo **hardcodes** `cdn.jsdelivr.net` in
`frontend/src/core/wasm/worker/bootstrap.ts` as a bare template literal with no config key, no
environment variable and no flag; its own bug #575 has been open since 2024-01-15 and was last touched
2026-05-19. So the CDN objection is *fixable for JupyterLite and unfixable for marimo* (as of 2026-08-22;
**superseded** by marimo 0.25.0's `--offline` export, measured in Round 86, below). And
accessibility is unassessed upstream: no JupyterLab/JupyterLite issue cites SC 1.4.1, 1.4.11, 1.4.13
or 4.1.3, and marimo has no accessibility documentation at all - absence of reports, not conformance.

**CORRECTION, Round 55: `pyvista-wasm` exists, and the reasoning that said otherwise is withdrawn.**
This section claimed the PyPI packages of that name are "third-party API lookalikes in a personal
namespace, not PyVista artifacts". Checked at source: `pyvista-wasm` **0.12.0 was published
2026-08-21**, Apache-2.0, the fourteenth release since 2026-03-25, by **Tetsuo Koyama
(`tkoyama010`)** - the **#5 all-time contributor to `pyvista/pyvista` with 683 contributions**, a core
maintainer rather than an impostor. It wraps `@kitware/vtk-wasm`, which is Kitware's own Apache-2.0
WebAssembly port of VTK, at v3.0.0 (2026-08-20). "Personal namespace" was read as evidence of
illegitimacy when it was only evidence of a namespace.

It is still declined, on grounds that are checkable rather than dismissive: pre-alpha with 6 stars and
not under the `pyvista` org; it fetches from **two** third-party origins by default (`unpkg` for the
UMD bundle, `jsDelivr` for a **22 MB** binary payload) and pins `vtk-wasm@1.7.4`, two majors behind
Kitware's current release; and, decisively, **this project has no three-dimensional data**. All five
`web/public/data/*/real_2d.json` are `[x, y, class]` where the third element is a binary label, not a
coordinate. The agreement scatter and the calibration plot are 2-D *by necessity* - their meaning is
distance from `y = x`, and a third axis destroys the read rather than enriching it.

*The notebook walkthrough reopens only when all four hold:* a Pyodide wheel exists for at least one of
CKKS/TFHE or an MPC runtime, so the notebook can execute the real pipeline; the runtime is self-hosted
from this project's own origin with a CI check that the kernel's package set matches the app's
lockfile; cold start is measured in-house, because **no citable benchmark exists** - the universally
repeated "6.4 MB, 4-5 seconds" is byte-identical boilerplate across the 2022 and current Pyodide
roadmaps and is not a measurement of any shipped version; and the four WCAG criteria above are tested
in-house. **For marimo specifically, a fifth:** it ships a supported way to move the runtime off
`cdn.jsdelivr.net`, which as of 2026-08-22 it does not. (It does since 0.25.0, 2026-09-23, and that condition is
met: Round 86, below.)

*The 3-D path reopens only when this project acquires data that is genuinely three-dimensional.* If it
ever does, the dependency to reach for is **`@kitware/vtk-wasm` direct from npm and vendored**, not
`pyvista-wasm` - whose only contribution is a Python code-generation layer this project has no
Python-in-browser tier to use, and whose defaults reintroduce the two third-party origins.

**What comparable projects actually do, which is the evidence this decision was missing.** Hugging
Face's `webml-community` org publishes 74 Spaces of which **72 are `sdk=static`** and zero are Gradio;
`Xenova` publishes 55 of which 52 are static; `transformers.js-examples` has 60 example directories
and **zero notebooks**. **No FHE or MPC project anywhere ships JupyterLite or marimo** - Zama's six
public Spaces are all `sdk=gradio`, i.e. server-side Python, and all were last modified in 2024. Where
JupyterLite genuinely is used - SymPy Live, the NumPy/SciPy/scikit-learn docs - the payload is always
pure Python and never a native crypto extension. The convergence is on bespoke static JS/wasm apps,
which is what this project already is.

**And an independent re-confirmation of `CS11`.** Zama's own documentation states that TFHE-rs's WASM
API "includes functionality for key generation, encryption, and decryption. **However, it does not
support FHE computations**" - reached from the opposite direction, by surveying live demos rather than
by reading the licence, and landing on the same conclusion.

### ETSI horizon, recorded because it has a date for the first time

**GS QKD 015 ed3 is V2.1.2 Stable draft (2026-05-27), TB approval 2026-12-02**, and GS QKD 014 ed2
(V1.3.1, Stable draft) carries the same approval date. **The "V3.1.1 draft" figure is refuted** -
zero hits for "3.1.1" on the work-item page and no v3 tag of any kind in the forge, whose in-progress
branch is named v2.1.2. Recorded so a later round does not re-import it from a search summary. No
current claim changes: `docs/pqc-roadmap.md`, `references/REFERENCES.md`, `src/qsh/qkd/kme.py` and
`web/src/lib/clientSdnController.ts` all correctly state V1.1.1 as the only published GS QKD 014
edition.

## Round 46: the fix changed one language again, and the gate was built so it could not see it


### The spine

`_decoy_secure_fraction` is reached only when `qkd_params` is supplied, and in the whole repository
only `src/qsh/qkd/optimize.py` ever supplied it. Every production Python surface called `run_bb84`
without it and went on computing the figure Round 45 condemned, removed from the browser, and wrote
three documents about:

| path | bit/pulse | secure bits |
|---|---|---|
| browser, after Round 45 | 0.002355 | 470 |
| **Python, all production call sites** | **0.008936** | **1,787** |

And `orchestration/crypto_agility.py` registered that path under the name **`"bb84-decoy"`**. The
name was the claim and the claim was false.

**Round 45's own gate was built so it could not see it.** It imported `_decoy_secure_fraction` and
called it directly - a private helper no production caller invokes. Pointed at what production runs,
resolved through the registry exactly as `QKDStage` resolves it, it is **red by 3.795x** on the
unmodified tree. Round 44's title was "the fix changed one language"; Round 45 did it again and
certified itself against the half it had already fixed.

Fixed at the registry, so `stages.py` inherits it, plus the three surfaces that bypass the registry.
A scope gate pins the class: no production call site may reach the legacy branch by omission.

### The block size turned out to be a security parameter

**THE THRESHOLD IN THIS SUBSECTION WAS WRONG AND THE CITATION UNDER IT WAS NOT IN THE PAPER.
CORRECTED IN ROUND 47, IN PLACE, because the numbers below were carried into five other files and a
silent edit would leave the propagation unexplained.** What Round 46 wrote: *"the positive-key
threshold for these device parameters is ~5e3 to 1.1e4 sifted bits (Rusca, Boaron, Grunenfelder,
Martin & Zbinden, Appl. Phys. Lett. 112, 171104, 2018)"*. Two failures, and the second is the worse
one.

**The attribution.** That paper states no positivity threshold anywhere. It compares the 1-decoy
against the 2-decoy protocol for privacy-amplification block sizes $`n_Z`$ from $`10^5`$ to $`10^{11}`$, and its own
sentence is that the 1-decoy approach wins *"unless a really big (> 10^11) or really small (< 10^5)
PA block size is applied"*. A number was attributed to a paper that does not contain it, and the
citation is what stopped anyone checking.

**The number.** `src/qsh/qkd/finite_key.py` now implements the paper's equations, and on this
project's own 50 km channel they put the threshold at **~$`10^{5}`$ sifted bits, about $`4 \times 10^{7}`$ pulses** - an
order of magnitude above the band that was published here. At the shipped 2,000,000 pulses the
single-photon lower bound `s^l_{Z,1}` is **NEGATIVE**, so no composable key exists at that block size
under any setting of the intensities, their probabilities or the basis bias; that was searched over
the paper's own variable set, not assumed.

**The refutation was already on the page.** Lucamarini et al., *Opt. Express* **21**, 24550 (2013),
Fig. 2: *"1.4x10^5 counts ... is the smallest sample size providing a positive rate"* at 50 km. Round
46 printed that one line below a band 13 to 28 times smaller and called it a corroborating primary
datum. It never corroborated that band. It agrees with the corrected figure, and it did so in the
next sentence for three rounds.

**How accurate our own number is, quoted wherever the threshold is quoted.** Validated against Rusca
et al.'s published Table I (SKR at $`n_Z = 10^7`$ for 26 / 46 / 56 / 64 dB), this implementation is
CONSERVATIVE by roughly 2-3x at moderate loss and by more at high loss, even after optimising the
intensities and the basis bias as the paper describes. Its threshold is therefore an UPPER bound on
what is required and is stated as an order of magnitude, never to two figures. What survives that
uncertainty: Round 46's 2,000,000-pulse block carried no composable key, since a factor of 2-3 cannot
rescue a negative count; the Round 46 band was far too small; and the citation was wrong independent
of any numerics.

**What Round 46 did, which stands on narrower ground than it claimed.** `qkd.pulses` 200,000 ->
**2,000,000** (1,244 -> 12,442 sifted bits), with `demo_alice_bob_pulses` and `sat_pulses` raised in
step - the satellite downlink had fallen to **223** secure bits, below the 256 needed to derive a
key, so satellite had silently stopped mixing QKD at all. That last consequence was real and is
unaffected. The finite-key argument for the raise was not: 2,000,000 does not clear the corrected
threshold either, so the raise landed in the right direction for a reason that did not survive
checking. Round 47 sized the fibre block against the COMPUTED threshold instead, and against a margin
rather than against the threshold itself, because a 2-3x conservative bound should not be taken at
its edge - `src/qsh/config/defaults.py` records the current value, the intensity re-optimisation that
lowers the pulse count needed, and the margin in composable bits. What the page publishes at 50 km is
still the ASYMPTOTIC decoy bound, labelled as one on every surface; the composable length is a second
quantity shown beside it, not a relabelling of the first.

**The honest residual, and it is bigger than Round 46 recorded:** at $`10 \times 10^{6}`$ the 800 km downlink yields
**~2,440 sifted bits** - a 5-seed mean of 2,442, spread 2,397 to 2,470, measured at the intensities
this round shipped ($`\mu = 0.3416`$, $`\nu = 0.1417`$). **This entry said ~3,660 for one round**, which is the
figure at the retired $`\mu = 0.5`$ / $`\nu = 0.1`$ (5-seed mean 3,582); this subsection was rewritten in the
same round that moved the intensities and the line was carried across without re-measurement. Round
46 measured its own figure against the refuted band and concluded ~$`30 \times 10^{6}`$ pulses and ~1.5 GB of Python
array would clear it; both figures fall with the band, and the residual is larger still at the
corrected intensities. Against the corrected fibre threshold the shortfall is well over an order of
magnitude, and the free-space threshold itself is
not quoted because it has not been evaluated - only its direction is safe, and it is the unhelpful
one, since 24.48 dB of loss means lower gain per pulse and a higher QBER at equal statistics. The
reason is physical rather than a setting. The free-space rate is asymptotic-only in a stronger sense
than the fibre one.

### Round 45's own caveat was wrong in both directions

It read "roughly 1,900 sifted bits" - a figure matching no computed quantity anywhere; it is 1,244.
And it called the result "a modelled upper bound, ~2.4x a real deployed link". Refuted: Li et al.,
*Nat. Photon.* **17**, 416-421 (2023), arXiv:2307.02364, measured **$`22.2 \pm 0.8`$ Mb/s at 50 km** on a
2.5 GHz clock = **$`8.88 \times 10^{-3}`$ bit/pulse** with full composable finite-key security - **3.8x HIGHER per
pulse than this project's figure**. It is not an upper bound on real hardware; it is the N->infinity
limit of a lower bound, and real hardware beats it.

### A real QCNN, in all three places the circuit lived

Everything named `qcnn_*` was a hardware-efficient ansatz - RY on every wire, a CNOT ring - scoring
**zero of five** Cong, Choi & Lukin structural elements. The model cards already described it
correctly; only the name was false, which is the harder version.

Now conv (one SHARED filter at every position) -> pool (rotation on the survivor conditioned on its
partner) -> register reduction -> fully-connected block. Parameters **51 / 76 / 101** at 4 / 8 / 16
qubits: increments of 25 and 25, a CONSTANT per doubling where the old ansatz doubled.

**The circuit existed in THREE places** - the trainer, the browser's own state-vector copy, and a
third Python inference path - and all three are ported in the same change. "Two implementations of
one thing" is this project's named recurring defect; here it was three, and the third surfaced only
because a test raised `IndexError` on the new weight shape.

Two measurements changed the design. A 2-angle shared filter underfits where the readout needs
several wires, so the filter is the expressive 8-angle two-qubit block. And odd registers were broken
outright: `layer_plan` computed `active //= 2` (9 -> 4) while the circuit did `active[0::2]` (9 -> 5),
leaving one wire that carried an encoded feature to the readout having never been convolved or
pooled. That collapsed finance at 9 qubits to accuracy **0.0517** on a 5% positive set and medical at
9 qubits to minority-F1 **0.0000**.

Retrained: medical 0.9186, finance 0.9767, telecom macro F1 0.6146, telecom-q7 0.5104. **8 and 9
qubits now agree exactly**, and that is a result rather than a coincidence - a shared filter cannot
allocate capacity to a wire carrying no feature, where the old ansatz gave it independent trainable
angles. Telecom is down from 0.8098 and that is reported: an 8-class readout needs 3 wires, so only
one pool stage is possible at 8 qubits and the architecture's depth cannot be used.

**EVERY NUMBER IN THAT PARAGRAPH WAS RE-MEASURED IN ROUND 47 AND ALL FOUR MOVED**, because the
multiclass readout was binning the class index over a discarded wire and the fully-connected block
was one shared scalar rather than a per-survivor unitary. **THEN ALL FOUR MOVED AGAIN IN THE SAME
ROUND**, when two classes of parameter turned out to be analytically dead. The intermediate figures -
medical accuracy 0.860465 (minority F1 0.8125), finance minority F1 0.84058 (accuracy 0.981667),
telecom macro F1 0.458324, telecom-q7 macro F1 0.500452 - are **SUPERSEDED** and belong to the
circuit that carried five dead angles; see "Round 47, continued" below. Current, from
`models/*/weights.json`: medical accuracy **0.883721** (minority F1 0.84375), finance minority F1
**0.735294** (accuracy 0.97), telecom macro F1 **0.510963**, telecom-q7 macro F1 **0.541894**.
Classical logistic regression on the identical splits is ahead on all three use cases, before and
after both retrains: 0.953488, 0.865672 and 0.976447 respectively.

The claim that 8 and 9 qubits agree exactly SURVIVES both retrains and is now measured on three
successive circuits - the two widths are **identical on every recorded metric** on both binary
corpora. That phrasing is deliberate and replaces "byte-identical", which was wrong of the
ARTIFACTS: the recorded metrics match exactly, but `theta` does not (max absolute difference $`1.1 \times 10^{-5}`$ on
finance, $`4.2 \times 10^{-6}`$ on medical), `bias` differs on both and `scale` differs on finance. See the
continuation section below, which states the same pair of facts. And the
claim that telecom fell survives too, further than Round 46 knew: part of 0.614583 was the discarded
wire's bit and was never the QCNN's to claim. The telecom-q7 figure has also crossed its 8-wire
sibling, which reverses the width finding the Round 45 entry above restates. See the Round 47
sections.

### Round 45's six gate defects, each the class it was fixing

`secretKeyRateNonDecoy` was an inert FIELD shipped in the same commit as the gate against inert
CONTROLS. That gate could be satisfied by a COMMENT, because it did not call `_code_only()` which the
same file defines - and `clientCompute.ts` carried the satisfying string inside the JSDoc Round 45
wrote to explain wiring it. `quantumSim.ts` documented the RETRACTED direction of an inequality its
own test asserts the other way. The log gate was self-perpetuating: `## Round 44, added in Round 45`
satisfied `now = 45`, so writing the PREVIOUS round's pointer discharged the CURRENT round's
obligation, forever. `_DEADLINE` was fixed at the opening `**` and left at the closing, so a clause
bolded as a whole still returned zero matches. And the `skr_per_pulse` rounding pair split.

**The deadline gate fired on Round 45's own changelog**, which quoted the pattern it had just fixed.
Making the marker case-sensitive is what lets narrative and obligation be told apart.

### Records corrected, each re-verified at primary source

Two of the research pass's own proposed corrections were refuted in its adversarial stage, so none
was applied on trust. IACR ePrint 2026/1282 is **BBM92**, 24-dimensional, binary, on simulated FSO
telemetry - not "this exact problem". PGS scoring files carry **no** `#license` header: PGS000004
downloaded from the EBI FTP has 14 `#` lines and none is a licence, which
`scripts/train/genomics_prs.py` has said correctly all along while two prose sites contradicted it.
`decoy_reference.py` had **four wrong equation numbers** against arXiv:quant-ph/0503005v2 - the key
rate is Eq. (1) not (33), `Y_i` is (7) not (6), `e_i` is (9) not (7), and $`e_0 = 1/2`$ is prose - in
the module whose docstring says it "exists to be CHECKED".

**Calibration: the denominator was wrong, and the correction is not a swap.** `calibration.py`
compared positive-EVENT counts against thresholds both papers state in calibration CASES;
`n_calibration` is 710,969, which is 355x the UAI figure. Read at source, ICML 2005 says the opposite
of the conclusion drawn from it: *"When there are 1000 or more points in the calibration set,
Isotonic Regression always yields performance as good as, or better than, Platt Scaling."* Platt is
retained anyway, because those papers benchmark balanced problems and at a 1-in-981 base rate the
binding quantity is plausibly the 2,321 positive events, which they do not address. Switching on a
sentence about case counts would repeat the same error in the other direction. Conditioned
`by **Round 48**`. **DEADLINE EXECUTED Round 49** - measured, and the paragraph above is wrong in
two places: the calibration set carries **801** events, not 2,321 (2,321 is the TEST split), and the
shipped `fit_platt` WAS fed a probability rather than a log-odds, which MADE its map return one
constant for nine of ten deciles - **FIXED LATER IN THE SAME ROUND**: `fit_platt` gained
`on_logit=True`, which carries the transform, the $`10^{-12}`$ clip and the published formula string with
the two floats; the teacher was retrained and the shipped map is now the logit arm
(`a = -0.5853491088584304`, `b = 1.6417462922842536`, `on_logit: true`). Isotonic and a correctly-fed Platt score within noise. Result and
recommendation: Round 49's section below, workings in
`references/finance-calibration-isotonic-vs-platt.md`.

### 5G-NIDD: the rejection is withdrawn and the adoption is NOT a drop-in

`DATA_LICENSES.md` rejected 5G-NIDD for carrying no licence string. Overturned at the authors'
repository of record - Fairdata/Metax, DOI 10.23729/e80ac9df-d9fb-47e7-8d0d-01384a415361 - which
returns **CC BY 4.0**, `access_type: Open`, `restriction_grounds: []`, verified today. IEEE DataPort's
"Subscription Required" is a mirror, not the repository of record.

**But it does not fill the gap it was expected to.** The telecom model classifies QKD-layer attacks
(`intercept_resend`, `photon_number_splitting`, `trojan_horse`, ...) from QKD physical observables
(`qber_mean`, `sift_ratio`, `multiphoton_rate`, ...). 5G-NIDD classifies network-layer attacks
(UDPFlood, SYNScan, ...) from 52 columns of flow statistics. **Measured overlap: zero in the label
space and zero in the feature space.** The reason telecom has no real dataset is that QKD attack
classification needs a physical QKD testbed under attack, and 5G-NIDD is a different problem rather
than a substitute. It is therefore adopted as a SEPARATE network-layer model, conditioned
`by **Round 48**`.

**DEADLINE EXECUTED Round 49.** Adopted as a separate network-layer model and published:
`telecom_ids.nidd`, `Daemons-Q/qsh-telecom-5g-nidd-gbm`, pinned at revision `b00628c5`. Corpus
fetched from the Fairdata repository of record (the token dance is a two-step POST to
`etsin.fairdata.fi/api/download/authorize`, NOT the 404 `download.fairdata.fi/authorize`, and the JWT
expires - so `NIDD_FETCH` is one pipeline). 1,215,890 rows, 9 classes, 39 usable features after
dropping 3 labels, 3 row identifiers, 5 bit-identical duration columns and 2 single-valued columns.
CC BY 4.0 attribution reaches a visitor on three surfaces, and the `attribution` field was backfilled
for ALL FOUR CC BY corpora in the same change rather than added for this one.

**The result worth publishing is not the model, it is the contrast.** On the 39 usable features:
macro F1 **0.9264**, accuracy **0.7609**, all 9 classes predicted. Restore the three integer row
identifiers - `Unnamed: 0`, `Seq`, `Offset` - and the identical configuration scores **0.9995 /
0.9997**, reproducing the 99.6-99.7% accuracies published on this corpus and costing **23.9 accuracy
points** when removed. Same shape as the Engelen et al. result on CIC-IDS2017 that this repository
already cites as its reason for reporting per-class F1 first.

Two things stated because they weaken it. **It is not a refutation of the published work**: those
papers' feature sets are unstated, so this establishes that the identifiers carry the signal here,
not that anyone used them. And the leak check fires on **21 of 39** features, not the 2 the design
predicted - top `Rate` 0.9941, `AckDat` 0.9928, `sTtl` 0.9920 - because each class was generated by a
different tool against a different service. The identifier contrast is therefore narrower than a
clean "three counters versus honest features" reading suggests, and `single_feature_leak_check` in
`models/metrics.json` records the full list rather than the design's prediction.

**The metric inversion is the opposite of every other model here** and the card says so: macro F1
0.9264 is the OPTIMISTIC figure and accuracy 0.7609 the pessimistic one, because Benign and UDPFlood
(39.3% and 37.6% of rows) mutually confuse - 23.7% of the test set - while the seven minority classes
score 0.98 to 1.00. `baseline` is deliberately `None`: the literature figures are accuracies and this
model is judged on macro F1, so putting them there would render an accuracy beside a macro F1.

## Round 47: the fix changed one language a fifth time, and the fifth one is this round's


Round 44's title was "the fix changed one language". Round 45 repeated it, Round 46 repeated it
again, and this round opened by finding the FOURTH instance inside Round 46's own commit - then
committed the FIFTH itself, in the QCNN, where a gate written earlier the same day caught it. A
SIXTH, in the third implementation of the same circuit, was found after that commit and is recorded
below with its status rather than folded into the narrative as though it had been caught in time.

### The fourth instance, and the gate that should have caught it was a file list

`demo_alice_bob_pulses` was raised 40,000 -> 400,000 in Round 46 **in the browser only**. Two Python
call sites of the same protocol kept the literal:

| surface | block size after Round 46 | consequence |
|---|---|---|
| `web/src/lib/config.defaults.json` | 400,000 | page reports a QKD-mixed session |
| `api/inference_service.py` | **40,000** | same panel, different block |
| `src/qsh/benchmark/alice_bob_e2e.py` | **40,000** | benchmark scored 73.0 with **`qkd_mixed: False`** |

At 40,000 the decoy bound yields **94** secure bits, under the **256** `derive_shared_key` needs, so
two demonstrations of one protocol disagreed about whether the quantum half contributed at all. Both
Python sites now read `get_config().web.demo_alice_bob_pulses`; neither spells a number.

**The gate that should have caught it iterated a hardcoded tuple of three paths**, under a docstring
reading *"stated as a property rather than a file list, because a gate whose scope names files is
this project's most-repeated defect"*. It was a file list. The scope is now derived from
`git ls-files` and parsed with `ast`, and no call site may spell a block size as a literal at a
`run_bb84` call at all - which is the stronger property, because a literal that agrees today is the
thing that stops agreeing later.

`tests/test_every_block_size_clears_the_band_the_config_names.py` adds the value side of the same
question: every integer config field whose name contains `pulses` must clear the computed threshold,
by introspection rather than by naming the two keys known to matter. A block that cannot clear it
must be DECLARED with a reason - `demo_sat_pulses` (24.48 dB at 800 km, physics rather than a
setting) and `optimize_n_pulses` (a per-evaluation sample, not a published block) are the two, and
"it would be slow" is explicitly not an admissible reason.

### The finite-key threshold, corrected in place in the Round 46 section above

The correction itself is written where the wrong number was published, at *"The block size turned out
to be a security parameter"*, because that band was carried into five other files and a silent edit
would leave the propagation unexplained. What this round BUILT, recorded here:

- **`src/qsh/qkd/finite_key.py`** implements Rusca et al.'s equations (1), (3), (4), (A16), (A19),
  (A21), (A22), (A23) of arXiv:1801.03443v2, each cited by number, so the repository computes the
  threshold it used to cite a band for.
- **It is checked against the paper's own Table I** - secret key rate at $`n_Z = 10^7`$ for 26 / 46 / 56 /
  64 dB - in `tests/test_finite_key_reproduces_the_published_table.py`. It comes out CONSERVATIVE by
  roughly 2-3x at moderate loss and more at high loss, so the threshold it computes is an upper bound
  on what is required. It is therefore quoted everywhere as an order of magnitude, **~$`10^{5}`$ sifted
  bits, about $`4 \times 10^{7}`$ pulses**, and never as the $`1.436 \times 10^{5}`$ / $`3.84 \times 10^{7}`$ the code returns.
- **The intensities moved to the finite-key optimum**, by differential evolution over exactly the
  variables the paper says it optimises:

| | mu | nu | asymptotic bit/pulse | positive-key threshold |
|---|---|---|---|---|
| shipped until Round 47 (asymptotic optimum) | 0.5 | 0.1 | 0.002368 | $`3.84 \times 10^{7}`$ pulses, ~2.0 GB of array |
| shipped now (intensities only, from the finite-key optimum) | **0.3416** | **0.1417** | **0.001977** | **$`1.41 \times 10^{7}`$ pulses, ~0.74 GB** |

  It COSTS 16.5% of the headline asymptotic rate and buys a **2.7x** smaller block. The two optima
  are in different places, which is the whole point: mu ~ 0.5 maximises a rate that assumes infinite
  statistics.

  **AND ONLY TWO OF THE FOUR OPTIMISED VARIABLES SHIPPED.** `optimise_parameters` searches mu, nu,
  `p_signal` and `p_z`, and its full solution also sets `p_signal` = 0.3764 and `p_z` = 0.5042, at
  which the threshold is $`1.31 \times 10^{7}`$ pulses. Neither has a shipped counterpart - there is no `p_signal`
  config field and `QKDConfig.basis_prob` is 0.5 - so the threshold that applies to this build is the
  **14,055,773** pulses the gate's own `_threshold()` computes, and both rows of the table above are
  at `p_signal` = `p_z` = 0.5 and therefore comparable. **This table said $`1.31 \times 10^{7}`$ / 2.9x for one
  round**, which credited the config with two variables it does not carry;
  `src/qsh/config/defaults.py` records the same correction.

- **`qkd.pulses` and `demo_alice_bob_pulses` are both 20,000,000**, past the $`1.41 \times 10^{7}`$ threshold with a
  margin rather than at its edge: **1,626** bits of composable key, while $`1.4 \times 10^{7}`$ sits just BELOW the
  threshold and yields **no composable key at all** (-12.0 bits). That is a factor of 1.42, which is
  thin given this implementation's own 2-3x uncertainty. (The "about 1,800 bits, against 217 at
  1.4e7" this bullet carried for one round are the optimiser's full-solution figures, not this
  build's; at the shipped `p` the $`1.4 \times 10^{7}`$ comparison point has no key.)
- What the page publishes at 50 km is still the **asymptotic** decoy bound, labelled as one on every
  surface. The composable length is a second quantity shown beside it, not a relabelling of the
  first.

### The QCNN multiclass readout was measuring a wire the circuit had discarded

The class index was binned by `i & (k-1)`, which reads wires 0..m-1. After pooling the survivors are
`[0, 2, 4, 6]`, so **wire 1** - the pooling control of the pair (0, 1), conditioned into wire 0 and
never touched again - supplied one bit of every class index while frozen at its PRE-pooling value.
`layer_plan`'s own docstring justifies stopping the register reduction early on the premise that the
readout wires ARE the survivors; the readout did not implement that premise. It now bins over the
survivors and records them as `readout.wires` = `[0, 2, 4]` in the **two MULTICLASS artifacts** -
`qcnn_telecom` (8 wires) and `qcnn_telecom_q7` (7 wires), 2 of the 6 QCNN artifacts. The four binary
artifacts are untouched by this fix and deliberately carry NO `wires` key: the trainer emits
`readout.kind` = `expval_z0` for them, a single `<Z0>` expectation that reads one surviving wire and
bins nothing. An earlier revision said "each artifact", and `docs/verification-log.md` said "every
`models/*/weights.json`" - a reviewer executing that on any of the four binary artifacts finds
nothing.

**Telecom's macro F1 falls 0.5692 -> 0.458324**, and the previous number was inflated by the defect.
**The published headline appeared to fall 0.614583 -> 0.458324, and that pairing crosses metrics**:
0.614583 was the previous run's ACCURACY - `git show 4ee258e:models/qcnn_telecom/weights.json`
records `test_macro_f1` = 0.5692 beside it - so the defect-attributable macro-F1 loss is **0.110876**,
not the 0.156259 this entry asserted for one round. The remaining 0.045 is the card mislabel that
this round's own new gate, `tests/test_a_model_card_states_what_its_weights_state.py`, exists to
catch; it is not the readout. The accuracy fall on its own is 0.614583 -> 0.502083 = 0.1125, so
0.156259 is only ever the cross-metric subtraction. Wire 1's bit encoded the register BEFORE pooling
mixed it away, which is information the architecture is supposed to have discarded. **0.458324 is
itself SUPERSEDED later in this same round by 0.510963**, when the dead parameters below were made
live; the fall it records is unaffected, and
every figure in the rest of this subsection is the pre-dead-parameter one. Four configurations were
run to see whether the loss was capacity rather than the fix, and **none of them recovered it** (macro
F1, corrected readout throughout):

| configuration | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| 8 wires, 6 layers | 0.4547 | 0.4567 | 0.4826 |
| 8 wires, 10 layers | 0.4448 | 0.4614 | 0.4732 |
| 12 wires, 6 layers | 0.4362 | - | - |
| 8 wires, 6 layers, per-survivor FC (SHIPPED) | **0.4583** | 0.4185 | 0.4553 |

Ten runs across four configurations did not find the missing **0.110876** - macro F1 against macro
F1, measured from the previous circuit's own 0.5692 and not from the 0.614583 the row above records
as an accuracy mislabelled as an F1. That is recorded rather than retried until something flattered,
and it is the evidence that the drop was the readout defect and not a capacity limit. The shipped
seed is the HIGHEST of its three, so the headline is the top of a spread and not a median; the seed
is deliberately not re-picked, because choosing one on test performance is test-set selection.

**Every published QCNN metric, as the artifacts stated them AT THIS POINT IN THE ROUND. The QCNN
column below is SUPERSEDED** by the retrain recorded in "Round 47, continued"; the classical and
floor columns are unchanged, because neither depends on the circuit. The table is kept because the
supersession is only checkable against what it replaced:

| artifact | headline | QCNN (SUPERSEDED) | classical LR | majority |
|---|---|---|---|---|
| `qcnn_telecom` | macro F1 | 0.458324 (acc 0.502083) | **0.976447** (acc 0.977083) | 0.152083 |
| `qcnn_telecom_q7` | macro F1 | 0.500452 (acc 0.541667) | **0.976447** | 0.152083 |
| `qcnn_finance` | minority F1 | 0.84058 (acc 0.981667) | **0.865672** (acc 0.985) | 0.948333 |
| `qcnn_finance_q9` | minority F1 | identical to `qcnn_finance` on every recorded metric | | |
| `qcnn_medical` | accuracy | 0.860465 (minority F1 0.8125) | **0.953488** (minority F1 0.939394) | 0.593023 |
| `qcnn_medical_q9` | accuracy | identical to `qcnn_medical` on every recorded metric | | |

**The classical baseline wins on all three use cases, as it did before the retrain.** Nothing here is
a quantum-advantage result and the direction of the comparison is unchanged; only its size moved.
That is still true of the current figures, which are tabulated in the continuation section below and
read from the same `models/*/weights.json` that
`tests/test_a_model_card_states_what_its_weights_state.py` checks each card against.

**The width conclusion REVERSED.** `references/qcnn-width-ablation.md` concluded that 8 wires beat 7
on telecom by +0.0786 macro F1, and Round 45 restated that as a five-seed median. With the corrected
readout, 7 wires scores 0.500452 and 8 wires 0.458324 - the narrower circuit leads by 0.042128.
**Those two figures are superseded by the continuation section; the reversal is not.** The mechanism
is consistent with the defect: at 7 wires pooling leaves exactly three survivors `[0, 2, 4]` and all
three are read, so there was never a spare pre-pooling bit to leak. Both figures are single-seed, on
both sides of the reversal, so this retires the old direction rather than establishing the new one.
The ablation carries a supersession banner and nothing in it is deleted.

### The fifth instance, committed by this round and caught by its own morning's gate

The fully-connected block became a **per-survivor** RY+RZ in the trainer (reordered to RZ+RY later in
the round - see "Round 47, continued"), per Cong, Choi & Lukin's
*"a unitary F on the remaining qubits"* - one shared scalar makes F a single global rotation, which
cannot distinguish the wires the class index is read from. The browser was left on the shared scalar.
Measured before it was caught: **maximum readout probability difference 0.45**, and the argmax class
disagreed on **39 of 64 telecom rows**. The deployed page would have served confident, wrong labels
from weights it could not interpret, while every structural test stayed green and both cards printed
the trained metrics.

`tests/test_the_qcnn_agrees_across_languages.py` is the numeric check that was missing: it executes
the browser's own `qcnnInfer` through esbuild + node on the artifact the browser actually loads and
compares class probabilities against the trainer's `circuit()` on the same inputs. It is green on
arrival, so it is **seeded** - a companion test perturbs one implementation's parameter layout and
asserts the comparison rejects it, because a gate never observed to fail is a gate nobody has
checked. The preprocessing contract is pinned in the same file, having been got wrong twice in ten
minutes while the comparison was being built.

Round 46 implemented this circuit in three places and asserted only that they had the same STRUCTURE.
They happened to agree, so the omission cost nothing and was invisible.

**AND A SIXTH INSTANCE, IN THE THIRD IMPLEMENTATION, FOUND AFTER THE COMMIT THIS ENTRY DESCRIBES.**
Stated with its status: it is in the working tree and NOT in `3c63ea8`, which is why it is written
here as a finding rather than as a fix. `src/qsh/qhe/qcnn_trained.py` - the numpy inference path, the
third of the three places the circuit lives - was still reading
`fc = float(theta[n_conv + stages])` and applying that one angle to every survivor. The trainer and
`quantumSim.ts` were both moved to the per-survivor block and this one was not, in the round named
for that defect, in the language that had already been fixed twice in it.

**It was not producing a wrong number, and that is the part worth recording.** Both artifacts this
module serves are BINARY, so they pool all the way to a single survivor; `theta[n_conv + stages]` is
then exactly that survivor's RY angle. **The second coincidence is HISTORICAL and must be read as
such:** under the RY-then-RZ ordering in force while the old form was live, the RZ it dropped was the
LAST gate before the readout and so commuted with the `<Z0>`. That argument was invalidated LATER IN
THIS SAME ROUND, when the fc block was reordered to RZ-then-RY - see "Two classes of parameter were
analytically dead" below - so there is no longer a trailing diagonal to commute. Measured against the
trainer of the revision that carried the old form, on that revision's weights and the 24 rows the
gate uses, the gap was **$`6.9 \times 10^{-7}`$** on finance and **$`1.4 \times 10^{-6}`$** on medical - float32 noise. Both
figures belong to that revision, not to the current tree.

Correct by two coincidences rather than by construction, and one artifact away from breaking: at
`readout_qubits = 2` on 8 wires the register pools to TWO survivors and the old form diverges from
the trainer by **0.0335** in class probability (0.0946 summed per row). That is the figure the repo's
own seeded gate produces -
`tests/test_the_qcnn_agrees_across_languages.py::test_the_old_fc_block_diverges_once_there_are_two_survivors`,
torch seed 1, 16 rows - re-measured on the current tree. **This entry said 0.2701 for one round**,
which is about 8x the reproducible value and matches no draw the repo pins; the divergence is
seed-dependent, so only the pinned seed's number is quotable, and the gate's own assertion is
`> 1e-2`, which is why nothing caught the overstatement. A shape check now raises rather than
applying whatever angles the artifact happens to carry.

### The decoy bound was handed the wrong error term, in three languages at once

`_decoy_secure_fraction` was passed `intrinsic_qber`, which is `misalignment + 0.5 * p_dark / eta`,
where Ma et al. want `e_det` - the probability that a detected SIGNAL photon lands in the wrong
detector. The dark-count contribution is the separate `e0 * y0` term inside the same function, so the
background was charged twice and the bound came out LOW - by how much depends on the intensities, and
an earlier revision of this sentence gave "0.57% and 18.9%" without naming them. **18.9% is not a
"low by" figure at any intensity pair**: it is the same gap with the WRONG bound as denominator, i.e.
how much the fix RAISES the number, which is the convention `docs/verification-log.md` correctly uses
for it. Both conventions, at both pairs:

| intensities | fibre 50 km | 800 km downlink |
|---|---|---|
| mu 0.5 / nu 0.1, in force while the double charge shipped | 0.5673% low (0.5705% raise) | **15.9152% low** (18.9276% raise) |
| mu 0.3416 / nu 0.1417, **shipped now** | 0.4984% low (0.5009% raise) | **13.6638% low** (15.8262% raise) |

The fibre figure rounds to 0.57% under both conventions, which is exactly what let the (0.57, 18.9)
pair be copied out of a "RAISES" sentence into a "LOW by" one without the mismatch showing. eta is
17.5x smaller on the downlink and the dark-count term correspondingly larger. Safe direction, wrong
number, and worst exactly where the link is hardest. Fixed in `src/qsh/qkd/bb84.py`,
`web/src/lib/quantumSim.ts` and `web/scripts/check_qkd.mjs` together, which is
the discipline the four previous instances exist to teach. `intrinsic_qber` stays correct for the
OBSERVED QBER, which is the quantity it names.

**THAT FIX WAS HALF RIGHT AND HAD TO COME BACK IN THE SAME ROUND, AND THE HALF IT GOT WRONG PUBLISHED
A KEY UNDER A FULL ATTACK.** It replaced `intrinsic_qber` with the BARE MISALIGNMENT, which removed
the double charge and silently unhooked the eavesdropper - `intrinsic_qber` was the only path by
which `eve_intercept_fraction` reached the bound. It also named THREE implementations of the decoy
algebra when there are four. Both are recorded in "Round 47, continued" below, with the measurements.

### Supporting, each one an instance of a class this register already names

- **`QKDParams` reads its intensities from config** instead of spelling `mu_signal = 0.5` and
  `mu_decoy = 0.1` as dataclass literals. Every production surface constructs a bare `QKDParams()`,
  so moving the shipped intensities in `QKDConfig` would have reached the browser through
  `config.defaults.json` and left every Python caller on the old pair - the same defect as the block
  size, in the same round, found by the cross-language rate identity rather than by reading.
- **`config.yaml` shadowing is gated rather than commented.**
  `tests/test_config_yaml_does_not_shadow_a_stale_value.py`: a value repeated in the YAML overrides
  the dataclass silently, so editing the default moves nothing.
- **Shipped QCNN weights are copied by `scripts/ship_qcnn_weights.py`**, not by hand. Six artifacts
  reach `web/public/data/` and a hand copy that misses one is exactly the split this round is named
  for.
- **The 5G-NIDD licence rejection is withdrawn in all three files that carried it**, not only in the
  fourth that recorded the overturn. Round 46 corrected the finding and left the rejections standing.
- **Every model card is gated against its own `weights.json`**
  (`tests/test_a_model_card_states_what_its_weights_state.py`), because a card is the surface a
  reader trusts and it had drifted from the artifact twice.

### The figures this round moved, and where they were corrected

The retrain changes numbers that six rounds of documents had propagated. Corrected as part of this
round's records pass, in place and with the superseded values left visible:

| file | figure | treatment |
|---|---|---|
| `docs/deliverable-verification.md` (Round 45 entry) | 0.8098, +0.0786 | superseded note beside the bullet |
| `docs/deliverable-verification.md` (Round 46 entry) | 0.9186 / 0.9767 / 0.6146 / 0.5104, 0.8098 | superseded note beside the paragraph |
| `docs/verification-log.md` (Round 28 entry) | medical accuracy 0.732558 | correction note under the table, row left as measured |
| `references/REFERENCES.md` | 0.7326, 0.7143, 0.8098, 0.809846, 0.714286 | current values inserted; ablation figures labelled as the retired circuit's |
| `references/qcnn-entanglement-ablation.md` | 0.714286, 0.809846, and a deleted circuit in the present tense | supersession banner, its first |
| `references/qcnn-vs-published-wdbc.md` | 0.7326 as the shipped accuracy | supersession banner, its first |
| `references/qcnn-width-ablation.md` | +0.0786 | banner written with the code change |

**Two of those files had never received a banner at all**, while their width-ablation sibling got one
in Round 46 - the entanglement ablation and the WDBC comparison both still described the pre-Round-46
ansatz, in the present tense, as the circuit this repository ships.

**And the entanglement ablation is no longer exact on the current circuit**, which is recorded there
rather than left for a reader to discover: `--no-entangle` gates the conv filter's CNOT and the
survivor ring in the fully-connected block, but the pooling stage is a CRY - a controlled rotation,
which entangles - and it is NOT gated. The file's own claim that "the ablation is exact rather than
approximate" was true of the ring-only ansatz it was measured on and is false of the QCNN.

## Round 47, continued: parameters the optimiser carried and could not move, and a key published under a full attack

This section is a continuation of the one above rather than a new round. Everything in it was found
after the entry above was written, by continuing to check the things that entry had just fixed - which
is how the fourth, fifth and sixth instances of the one-language defect were found too.

### Two classes of parameter were analytically dead

Dead in the strict sense: carried by the optimiser, counted in the parameter count, and **unable to
move the readout at any input**. There were two of them and they had different mechanisms.

**1. The fully-connected block's per-survivor RZ.** It was applied AFTER the RY, and the only
operations after that block are a CNOT ring - a basis permutation - and `|amplitude|^2`, which
discards phase. A diagonal gate applied last cannot move a computational-basis readout, and on the
two binary artifacts it commutes with the `<Z0>` it is measured in.

RE-MEASURED, WITH THE RECIPE, BECAUSE THE FIRST SET OF FIGURES HERE HAD NEITHER. An earlier revision
of this paragraph read "moving every fc RZ by 1.234 rad changed the telecom readout by 5.96e-08 and
the finance readout by 8.94e-08 - float32 noise - against 2.6e-01 and 5.9e-01 for the RY angles
beside them", with no seed, no inputs and no command, on weights that a later retrain in this same
round replaced. Those figures are WITHDRAWN. The procedure that replaces them: reconstruct the
pre-fix order from `git show 8017538^:scripts/train/qcnn_variational.py`, take each artifact's
`theta` from `models/qcnn_*/weights.json`, feed `x = tanh(randn(8, n_qubits) * 0.7)` at
`torch.Generator().manual_seed(0)`, add 1.234 rad to every fc RZ angle - and separately to every fc
RY angle - and take `max |delta|` of `circuit()`:

| artifact | fc RZ, pre-fix order | fc RY, pre-fix order | fc RZ, shipped order |
|---|---|---|---|
| `qcnn_telecom` | **$`5.96 \times 10^{-8}`$** | $`1.77 \times 10^{-1}`$ | $`2.28 \times 10^{-1}`$ |
| `qcnn_telecom_q7` | **$`1.19 \times 10^{-7}`$** | $`3.64 \times 10^{-1}`$ | $`1.59 \times 10^{-1}`$ |
| `qcnn_finance` | **$`5.96 \times 10^{-8}`$** | $`9.89 \times 10^{-1}`$ | $`4.82 \times 10^{-2}`$ |
| `qcnn_medical` | **$`8.94 \times 10^{-8}`$** | $`5.12 \times 10^{-1}`$ | $`7.16 \times 10^{-2}`$ |

The three pre-fix RZ figures are float32 ULPs - $`2^{-24}`$, $`2^{-23}`$ and $`1.5 \times 2^{-24}`$ - so the angles were
inert rather than weak, which is the claim. `8.94e-08` belongs to MEDICAL under this recipe, not to
finance as the withdrawn sentence had it. These angles were added earlier in this same round, for
faithfulness to Cong, Choi & Lukin's "a unitary F on the remaining qubits". Half of what was added
was decoration.

**2. The 8th conv angle of each stage's final layer round.** An `rz` on the wire pooling is about to
discard. Its only later interaction is as the CONTROL of a CRY, which is diagonal in that wire's
basis, and then marginalisation at readout. That was 3 of 72 conv angles on the binary models and 1
of 48 on telecom, **carried since Round 46**.

**THE FIX WAS ORDERING, NOT DELETION.** RZ before RY in both places, so the phases RZ writes are
mixed back into amplitudes by the RY that follows. No parameter was removed and no count changed;
what changed is how many of them the readout can see. Measured on the same perturbation after the
change, per artifact: **$`4.82 \times 10^{-2}`$ to $`2.28 \times 10^{-1}`$** - the right-hand column of the table above. A single
`1.4e-01` was quoted here for one rewrite; it matches no artifact under the stated recipe and is
withdrawn with the rest of that set.

Counted per artifact, by perturbing every angle under the pre-fix ordering:

| artifact | angles | dead before the fix | which |
|---|---|---|---|
| `qcnn_telecom` | 57 | **5** | 4 fc RZ, one per survivor, plus `theta[47]` |
| `qcnn_telecom_q7` | 55 | **4** | 3 fc RZ, one per survivor, plus `theta[47]` |
| `qcnn_finance`, `qcnn_finance_q9` | 77 | **4** | `theta[76]` plus `theta[23]`, `theta[47]`, `theta[71]` |
| `qcnn_medical`, `qcnn_medical_q9` | 77 | **4** | the same four indices |

**The gate is a property over ALL parameters, not a check for this mistake.**
`test_every_trainable_parameter_reaches_the_readout` in
`tests/test_the_qcnn_has_the_structure_the_name_claims.py` perturbs EVERY parameter at five
(width, readout, layers) configurations and fails if any one of them cannot move the output. The
specific error is not the interesting one: a circuit that ends in a diagonal gate, that pools a wire
away before its angle is used, or that indexes past the end of a block all produce the same
condition, and all of them are invisible to accuracy - the model simply trains the parameters that
work - and to a parameter count, which counts angles rather than asking whether they do anything.

### The measured effect of making them live is MIXED, and is not presented as a win

| artifact | headline metric | before | after | change |
|---|---|---|---|---|
| `qcnn_telecom` | macro F1 | 0.458324 | **0.510963** | +0.053 |
| `qcnn_telecom_q7` | macro F1 | 0.500452 | **0.541894** | +0.041 |
| `qcnn_medical` | minority-class F1 | 0.8125 | **0.84375** | +0.031 |
| `qcnn_finance` | minority-class F1 | 0.84058 | **0.735294** | **-0.105** |

**Three improved, one regressed, and the regression is larger than any of the three gains.** What is
established is that four or five angles per circuit that could not affect the output at any input can
now affect it - a defect fixed whichever way each metric went. What is NOT established is that the
change improves this architecture: reordering the gates also changes how `torch.randn` is consumed,
so every initialisation moved as well, and the retired five-seed ablations on these corpora spanned
0.32 to 0.80 (finance) and 0.62 to 0.93 (medical) on exactly these metrics. Single-draw moves of this
size sit inside those widths. **A seed sweep on the current circuit has not been run**, and the seed
is deliberately not re-picked to recover the finance figure, because choosing one on test performance
is test-set selection.

### Every published QCNN metric, current, with its classical baseline and its floors

Read from `models/*/weights.json`. `tests/test_a_model_card_states_what_its_weights_state.py` checks
each card against the file in its own directory, and was RED on all six cards until they were
rewritten to these values.

| artifact | headline | QCNN | classical LR, identical split | floor |
|---|---|---|---|---|
| `qcnn_telecom` | macro F1 | 0.510963 (acc 0.554167) | **0.976447** (acc 0.977083) | uniform 0.125, constant 0.027778, majority acc 0.152083 |
| `qcnn_telecom_q7` | macro F1 | 0.541894 (acc 0.585417) | **0.976447** (acc 0.977083) | as above |
| `qcnn_finance` | minority F1 | 0.735294 (acc 0.97) | **0.865672** (acc 0.985) | all-positive F1 0.098257, majority acc 0.948333 |
| `qcnn_finance_q9` | minority F1 | identical to `qcnn_finance` on every recorded metric | | |
| `qcnn_medical` | accuracy | 0.883721 (minority F1 0.84375) | **0.953488** (minority F1 0.939394) | all-positive F1 0.578512, majority acc 0.593023 |
| `qcnn_medical_q9` | accuracy | identical to `qcnn_medical` on every recorded metric | | |

**THE CLASSICAL BASELINE STILL WINS ON ALL THREE USE CASES.** It won before the Round 46 rewrite,
before the readout correction, and before this one. Nothing in this round is a quantum-advantage
result; the direction of the comparison has never changed and only its size has moved. Every circuit
does clear its floors, which is the only thing the aggregate numbers establish.

### The telecom headline has now moved four times, and this is all four

Stated once, plainly, because the number is quoted in several documents and three of the four are
wrong as a baseline for a different reason each.

| figure | what it was measured on |
|---|---|
| 0.809846 | the RETIRED hardware-efficient ansatz replaced in Round 46. A different circuit. **Never this one's baseline.** |
| 0.614583 | published as macro F1 by an earlier card rewrite. It was the ACCURACY of that run, not an F1. |
| 0.458324 | the real QCNN with the readout corrected to bin over surviving wires - the first true macro F1 of this architecture. |
| **0.510963** | **current**, after the dead parameters were made live. |

The first row is the one to watch for: it is the largest, it belongs to a deleted circuit, and it is
what an older document offers a reader asking what telecom scored.

### The width reversal holds and the gap NARROWED (0.042128 -> 0.030931); the pad wire is still inert

| telecom macro F1 | 8 wires | 7 wires | delta |
|---|---|---|---|
| superseded, Round 40/45 finding | 0.8098 | 0.7312 | +0.0786 for 8 wires |
| superseded, corrected readout and FC block | 0.458324 | 0.500452 | -0.042128, 7 wins |
| **current** | **0.510963** | **0.541894** | **-0.030931, 7 WINS** |

Two independent retrains now agree on the sign, having moved both sides. Both remain single-seed, so
this retires the published direction rather than settling the opposite one; `QC22` still applies.
`references/qcnn-width-ablation.md` carries the updated banner and nothing in it is deleted.

**Pad-wire inertness holds on both binary corpora**: finance 8 against 9 wires and medical 8 against
9 wires are identical on every recorded metric, for the third successive circuit. And the one place
the widths did differ has closed. Before this fix, 4 of 77 trained angles differed between the widths
by more than $`10^{-4}`$ - exactly the four the `<Z0>` readout could not see, drifting on numerical noise
because no gradient reached them. Now **zero of 77 differ by more than $`10^{-4}`$**: the largest
disagreement anywhere is $`1.1 \times 10^{-5}`$ on finance and $`4.2 \times 10^{-6}`$ on medical, with `scale` bit-identical
between the medical widths.

### The browser published a full-strength key under a complete intercept-resend attack

**MEASURED before the fix: at `eve_intercept_fraction` = 1.0 the browser reported 0.001976547
bit/pulse and 395 secure bits at a QBER of 0.2598 - unchanged, to every printed digit, from eve = 0.**
A page with a control labelled "Eve intercept fraction" moved the displayed QBER and nothing else.

Two causes, and the first is this round's own doing. The entry above replaced `intrinsic_qber` with
the BARE MISALIGNMENT in `_decoy_secure_fraction`, which removed a genuine double-charge of the dark
counts and, in the same line, **removed the only path by which `eve_intercept_fraction` reached the
bound**: `transmittance` does not depend on it and `E_mu` is modelled rather than measured, so with
the eavesdropper gone from `e_det` the decoy bound became independent of the attack. Second, the
browser had no counterpart to Python's `pp_threshold` abort, so even a QBER far above the
post-processing limit produced a key rather than a refusal. Python survived only because that abort
fired; the browser had nothing to fall back on.

Fixed as `e_det = misalignment + 0.25 * eve_intercept_fraction` in both languages - Ma et al.'s
`e_det` is the error on DETECTED SIGNAL photons, which is exactly what intercept-resend causes, at
the textbook 0.25 rate, while the dark-count term stays where it belongs as `e0 * y0` inside the same
function - plus porting the `pp_threshold` abort into `web/src/lib/quantumSim.ts`. After, at 200,000
pulses on the default 50 km fibre, **identical in both languages to every digit printed**:

| `eve_intercept_fraction` | bit/pulse | secure bits | what stops it |
|---|---|---|---|
| 0 | 0.001976547 | 395 | nothing; this is the published figure |
| 0.2 | 0.000058995 | 11 | the decoy bound, degraded 33x |
| 0.3 | 0 | 0 | the decoy bound reaches zero |
| 0.35 and above | 0 | 0 | `pp_threshold` = 0.11 exceeded; post-processing ABORTS |

The eve = 0 row is what the page used to print at eve = 1.0. **A protocol that does not abort has not
checked for Eve; it has only drawn her a QBER.**

### `clientOptiQKD.ts` was a FOURTH implementation of the decoy algebra, and the commit that fixed three did not name it

The entry above says the error term was fixed "in three languages at once" and lists
`src/qsh/qkd/bb84.py`, `web/src/lib/quantumSim.ts` and `web/scripts/check_qkd.mjs`. A grep for
`e0 * y0` returns FOUR files. `web/src/lib/clientOptiQKD.ts` computes the same bound for the
surrogate-model baseline and was left on `intrinsicQber`.

**Measured gap while it was behind**: 0.498% low on the 50 km fibre (0.001966695848615933 against
`bb84()`'s 0.001976547318720314) and **13.664% low on the 800 km free-space downlink**
($`4.793756674 \times 10^{-5}`$ against $`5.552428392 \times 10^{-5}`$). Both numbers are rendered in the SAME panel -
`qkd_surrogate_skr_default` sits beside `skr_per_pulse` - so a visitor could read two figures for one
channel and see them disagree. Now 0.000% on both.

This is the SEVENTH instance of the one-language defect, counting from the fourth named in the entry
above, and the sharpest: the commit whose subject line is that a fix reached one language enumerated
three call sites of four.

### Every browser-side cross-language gate was SKIPPING in GitHub CI

The gates that execute the browser's own TypeScript through esbuild and node, and compare its numbers
against Python's, are the only checks in this repository that can see a change reaching one language
and not the other - which is this round's entire subject. They guard on
`if not ESBUILD.exists(): pytest.skip(...)`. `web/node_modules` is gitignored and the Python CI job
installed no Node, so on a fresh checkout they reported SKIP and the workflow went green.

**MEASURED on a clone of the tip with no `web/node_modules`: 21 collected, 11 passed, 10 SKIPPED** -
6 in `tests/test_the_browser_computes_the_bound_the_page_names.py` and 4 in
`tests/test_the_qcnn_agrees_across_languages.py`. This entry said 20 / 11 / 9 for one round; that was
the count one commit earlier, and the commit that published it added a 21st gate which skips too.

Proven consequence, with the seeding procedure stated: replace the per-survivor `fcAt` pair in
`quantumSim.ts` with `for (const q of active) RY(q, w.theta[nConv + stages]);` - the pre-Round-47
shared scalar - and `tests/test_the_qcnn_agrees_across_languages.py` fails FOUR gates when esbuild is
present, at maximum readout differences **0.399170** (telecom-q7), **0.331032** (telecom),
**0.016233** (medical) and **0.008699** (finance), while the entire workflow passes when esbuild is
absent. **The single 0.585 this entry quoted is HISTORICAL and was stale in its own commit:** it
reproduces exactly - 0.585404 on telecom - against the PRE-RETRAIN weights of `f5861c9`, and the
commit that published the figure retrained all six artifacts in the same change. The local runner
`scripts/ci_local.sh` was therefore strictly STRONGER than CI, which is the reverse of what a CI gate
is for.

`.github/workflows/ci.yml` now installs Node 22, runs `npm ci` in `web/`, and sets
`QSH_REQUIRE_BROWSER_GATES=1`, which turns the skip into a failure. A gate that cannot run is not a
gate that passes; it is a gate nobody is running.

### The figures this continuation moved, and where they were corrected

| file | treatment |
|---|---|
| all six `models/qcnn_*/README.md` | rewritten to their own `weights.json`, per-class tables regenerated from `per_class_f1`; previous headlines marked superseded, not deleted |
| `references/qcnn-width-ablation.md` | Round 47 banner updated with the new width figures and the mixed-effect table; both superseded rows kept |
| `docs/deliverable-verification.md`, Round 46 section | the four intermediate figures marked SUPERSEDED in place, current values added beside them |
| `docs/deliverable-verification.md`, Round 47 section | 0.458324 / 0.500452 / 0.84058 / 0.8125 / 0.860465 marked superseded where they appear as current; the four-configuration sweep kept as capacity evidence |
| `references/REFERENCES.md`, `references/qcnn-entanglement-ablation.md`, `references/qcnn-vs-published-wdbc.md` | current values inserted where the previous retrain's figures were being presented as current |
| `docs/verification-log.md`, Round 47 entry | the list of quantities a visitor can see, and which have moved since the last walked bundle, extended with the eavesdropper and QCNN changes |

### Every Round 47 figure an adversarial re-measurement found wrong, and what it is now

The round above wrote a large number of quantitative claims. They were re-measured against this tree,
one at a time, and the ones below did not hold. Each row states what was CLAIMED, what is MEASURED,
and by what. Nothing here changes a conclusion; the directions all survive. What changed is that a
figure was quoted from a superseded intensity setting, from a pre-retrain artifact, from a different
metric, or with no recipe at all - which is the same class of defect as the one-language fix this
round is named for, in the numbers rather than in the code.

| claimed | measured | how |
|---|---|---|
| held-out sizes 171 / 1200 / 960 on the six cards | **86 / 600 / 480** | the trainer recorded validation PLUS test as `n_test`; the metrics were always on the smaller slice |
| telecom "the missing 0.156" | **0.110876** | 0.5692 (the previous artifact's macro F1) minus 0.458324; 0.156259 subtracted a macro F1 from an ACCURACY |
| "the two agree to 2.4e-07" (finance, medical cards) | **$`1.1 \times 10^{-6}`$** finance, **$`4.7 \times 10^{-7}`$** medical at 24 rows | the repo's own parity harness on the CURRENT weights; $`2.4 \times 10^{-7}`$ is the pre-Round-47 circuit |
| "0.57% low on fibre, 18.9% low on the 800 km downlink" | **0.4984% / 13.6638% low** at the shipped intensities; 0.5673% / 15.9152% low at mu 0.5 / nu 0.1 | 18.9% is the RAISE convention, not "low by", at any pair |
| "20 collected, 11 passed, 9 skipped" | **21 collected, 11 passed, 10 skipped** | fresh clone of the tip with no `web/node_modules` |
| "0.2701 divergence at readout_qubits=2" | **0.0335** | the repo's own seeded gate for that claim, torch seed 1, 16 rows |
| "fails these gates by a readout difference of 0.585" | **0.399170 / 0.331032 / 0.016233 / 0.008699**, four gates | seeding the old shared scalar at the tip; 0.585404 reproduces only against `f5861c9`'s pre-retrain weights |
| "`readout.wires` in every `models/*/weights.json`" | **the two multiclass artifacts**, 2 of 6 | the four binary ones carry `readout.kind` = `expval_z0` and no `wires` key |
| "at 10e6 the 800 km downlink yields ~3,660 sifted bits" | **~2,440** (5-seed mean 2,442) | `run_bb84` on the shipped free-space channel at the shipped intensities |
| "77.922% at every one" for the OptiQKD improvement | **113.429%** at seed 0, 106.354 to 113.431 across seeds 0-4 | `optimize_qkd`; the INVARIANCE across pulse counts is real and is what the exemption rests on |
| "at 40_000 the decoy bound yields 94 secure bits" | **79** | `run_bb84(40_000, 50 km)`; 94 is the mu 0.5 / nu 0.1 figure |
| Round 45 note giving 0.500452 / 0.458324 as the corrected circuit's answer | **0.541894 / 0.510963** | `models/qcnn_telecom{,_q7}/weights.json`; the older pair is now marked superseded in place |
| the dropped RZ "commutes with the `<Z0>`" | true of the RY-then-RZ ordering only | the fc block was reordered to RZ-then-RY later in the same round |
| 8-vs-9 wires "byte-identical" | **identical on every recorded metric**; `theta` differs by $`1.1 \times 10^{-5}`$ / $`4.2 \times 10^{-6}`$ | key-by-key diff of the two artifacts |
| dead-parameter figures $`5.96 \times 10^{-8}`$ / $`8.94 \times 10^{-8}`$ / $`2.6 \times 10^{-1}`$ / $`5.9 \times 10^{-1}`$ / $`1.4 \times 10^{-1}`$ | re-measured per artifact with the recipe stated - see the table in "Two classes of parameter were analytically dead" | pre-fix circuit from `8017538^`, shipped theta, torch seed 0 |
| "the largest of the four effects" (+0.053, telecom card) | the largest of the three GAINS; the finance regression of -0.105286 is twice as large | the four before/after pairs read from the artifacts at each commit |
| "the reversal holds and WIDENS" / "the gap GREW" | the gap **NARROWED**, 0.042128 -> 0.030931 | the two macro-F1 pairs the same sentences quote |
| finance_q9 / medical_q9: "both of those figures belong to the Round 46 circuit" | only one does; 0.813559 / 0.813953 are the RETIRED ansatz's stored metrics | `git show e94ea90:models/qcnn_*_q9/weights.json` |
| width ablation: Round 46's 0.976667 "made 0.84058" | an accuracy against a minority-class F1; finance ROSE on both metrics over that step | the artifacts at `4ee258e` and `3c63ea8` |
| "1.31e7 threshold, ~1,800 bits at 2e7, 217 bits at 1.4e7" | **$`1.406 \times 10^{7}`$**, **1,626** bits, and **no key at all** (-12.0 bits) at $`1.4 \times 10^{7}`$ | the shipped config ships two of the optimiser's four variables; `p_signal` and `p_z` are not config keys |

One correction in this pass was itself wrong, and it is recorded because that is the same failure
one level up. The "0.45 max readout difference, argmax disagreeing on 39 of 64 telecom rows" in
`web/src/lib/quantumSim.ts` was withdrawn as unrecoverable, on the grounds that two retrains had
replaced the artifacts. It is recoverable: checking out `3c63ea8`, using ITS trainer and ITS
`models/qcnn_telecom/weights.json`, and collapsing only the fully-connected block to the shared
scalar reproduces **0.585404 with 8 of 8 argmax disagreements at $`n = 8`$**, and **0.598319 with 62 of
64 at $`n = 64`$**, on rows built as `tanh(standardise(randn(n, 7) * 0.7))` at torch seed 0.

The published figures therefore UNDERSTATED the defect rather than overstating it - the only claim
in this round's record that erred in that direction - and 39 of 64 is reachable only by feeding the
trainer unstandardised rows, which violates the preprocessing contract the round's own test file
documents. A claim withdrawn for being unmeasurable, when it was measurable all along, is the same
defect as a claim asserted without measurement.

## Verification assets added in Rounds 22-23

Two checks now exist that assert against sources OUTSIDE this repository. That is the point of both:
every other test in this suite asserts that the code does what the code was written to do, which
cannot catch a shared misunderstanding.

**`tests/test_decoy_reference.py` (13 tests) against `src/qsh/qkd/decoy_reference.py`.** Reproduces
Ma, Qi, Zhao and Lo, Phys. Rev. A 72, 012326 (2005) with the GYS parameter set, and the GLLP
tagged-fraction bound (QIC 4, 325). None of the asserted numbers originated here:

| Assertion | Published | Measured |
|---|---|---|
| tagged fraction at $`\mu = 0.1`$, zero distance | > 1 | 1.0417 |
| decoy max distance | over 140 km | 142.2 km |
| non-decoy max distance | about 42 km | 39.8 km |
| decoy $`R/\eta`$, flat, linear in $`\eta`$ | 0.11 | 0.1136 |
| non-decoy $`R/\eta^2`$, flat, quadratic | 0.15 | 0.1510 |

[2026-11-08: the two "Published" values below the distances were not read from the paper. 0.11 is its closed form above Eq. (12), which has no $`q`$; 0.15 is this model's own output. See "Round 86, 2026-11-08" below.]

The trap this closed is worth keeping: the published curves are plotted for efficient BB84 where the
sifting factor $`q \to 1`$, while this project runs standard BB84 at $`q = 1/2`$. Reproducing them with
$`q = 1/2`$ gives values at exactly HALF the published ones - close enough to read as a fitting
discrepancy, wrong enough to void the comparison. `q_sift` is explicit and a test pins the factor.

**`npm run check:pqc` (`web/scripts/check_mlkem_modulus_vectors.mjs`).** FIPS 203 section 7.2
negative vectors from C2SP/CCTV, plus a FIPS 204 size and round-trip check. It found the pinned
`@noble/post-quantum` 0.2.1 accepting **all 2,595** malformed encapsulation keys; 0.6.1 rejects all
of them. The checker was itself validated against the known-bad build - 3 FAILs and exit 1 on 0.2.1,
all-OK on 0.6.1 - because a conformance script that always passes is worse than none.

**`check:pqc` now gates, as of Round 31.** It is step **8/8** of `scripts/ci_local.sh` and a step in
CI's `web` job, and `make check-pqc` runs it alone. The blocker recorded here for four rounds was
that it fetched its vectors; the resolution was not an offline-*tolerant* mode, because tolerance was
the trap. The vectors are CC0-1.0, so a 56 KB snapshot is vendored at `web/scripts/vectors/`, pinned
to an upstream commit with per-file SHA-256 in `PROVENANCE.txt`, and `--live` still checks the current
published set. There is deliberately no fallback in either direction: a missing snapshot exits 1
saying the check did not run, and `--live` exits 1 if the network fails. A skip-on-error version of
this particular check would have reported the known-bad 0.2.1 build as clean, which is the single
outcome it exists to prevent.

**The re-validation record here was wrong in two ways and is corrected in Round 33.** It said: "exit 0
with 2,595 rejected on a clean tree; exit 1 on a missing vector file; exit 1 and '779 rejected, 1
accepted' when a well-formed key is smuggled into the malformed set." Three re-validations, against a
checklist row (`RI9`) that requires **five** - clean 0, empty 1, truncated 1, tampered 1, missing 1 - and
the third of the three **can no longer be produced by the code that ships**.

Round 32 added a SHA-256 assertion on the vendored gzip, and it runs inside `loadVectors`, **before**
`gunzipSync`. The smuggle test kept the vector count at 780, which is exactly ML-KEM-768's count, so it
was built to slip past a count assertion - and that is precisely the case the hash catches. Any
modification to the vendored gzip now exits at the hash check printing "vendored snapshot does not match
its recorded SHA-256", so "779 rejected, 1 accepted" is unreachable on the vendored path. The script's
own comment states that the hash fires first and catches empty, truncated and tampered files alike, and
records it as measured; nobody then re-read the record quoting the superseded output. **A fix can
invalidate a test as easily as it can invalidate a claim, and only the claim gets re-read.**

**Outstanding, NARROWED in Round 43 - and this paragraph was overstating it.** It said the five-way
re-validation was outstanding. It is not: the five-row table, with each exit code and each printed
message, is transcribed at `docs/verification-log.md:434-444` under "The measurement this file is the
recorded home for, and which existed only in a commit message". Round 33 did what the condition above
asked for, and this sentence was never reduced to what remained.

Round 43 found it by grepping this repository for `RI9` in that file, getting **zero hits**, and
concluding the transcription had never happened. The grep matched the ROW ID; the measurement is
recorded under its own heading and does not name the row. **A search for the label is not a search for
the thing** - which is the same defect as everything else in this section, committed while auditing it.

What is genuinely outstanding is **one case of the five**: the smuggled well-formed key. It cannot be
run as written, because the SHA-256 fires before `gunzipSync`, so any record of it has to state **how
it got past the hash** - either re-vendor with the recomputed hash, so the count assertion is the line
of defence under test, or use `--live`, where there is no hash at all. **Resolve or condition by
**Round 45**. DEADLINE EXECUTED Round 45**, by the first route, and here is what it produced.

The case was run as a **bad re-vendor**, which is the one situation the file's own comment says the
count check exists for: `ML-KEM-512.txt.gz` was truncated from 775 vectors to 770, re-gzipped, and its
SHA-256 recomputed and written into `SETS` - so the hash gate is satisfied by a file that is genuinely
short. Measured output:

```
  ML-KEM-512: expected 775 vectors, read 770.
  This is NOT a pass. A truncated or empty snapshot tests nothing, and testing
  nothing reports zero acceptances - which is what a clean run also reports.
PQC conformance: 1 check(s) FAILED.          (exit 1)
```

So the count assertion **is** the line of defence once the hash is made to agree, and the failure text
names the confusion it prevents: zero acceptances from an empty file reads identically to zero
acceptances from a clean run. The vectors and the checker were restored immediately and re-verified
green (775 / 780 / 1040, 0 accepted). What this does NOT establish is a case where a *well-formed but
wrong* key is accepted - no such vector was constructed, and the honest scope of this discharge is the
truncation route, which is the route the code was written to survive.

## What this project cannot verify, and says so

- **No QKD hardware exists here.** Every SKR and QBER comes from an analytic channel model. There is
  no browser API for quantum communication and there will not be one.
- **The security model is semi-honest ON THE PATHS WHERE IT IS - and this bullet was a blanket claim
  that is false about the browser's non-linear layer. Corrected in Round 33.** It read "The security
  model is semi-honest. Malicious security was designated in Round 1 and never built", which made this
  the longest-carried item in the project. `web/src/lib/clientMPC.ts` runs `mpc-framework` over
  `emp-wasm-engine`, and `emp-wasm` is a WASM build of `emp-toolkit/emp-ag2pc` and `emp-agmpc` -
  **authenticated garbling**, Wang, Ranellucci and Katz, CCS 2017 (IACR ePrint 2017/030), titled
  "Authenticated Garbling and Efficient **Maliciously Secure** Two-Party Computation". Three other
  documents here describe it correctly as authenticated garbling; this register generalised from the
  paths where semi-honest is true. Same shape as the SEAL 4.4.0 advisory: **the register was wrong in
  the understating direction while the documents an audit would flag as overclaiming were right.**
  Semi-honest, scoped: MPyC / Shamir in `mpc/secret_inference.py`, the keyed-hash PSI, and
  `qsmpc/qot.py`. The caveat on the malicious-secure path is not about the protocol - both parties share
  one JS heap, so party separation is notional and this demonstrates a malicious-secure protocol rather
  than two mutually distrusting hosts (`clientMPC.ts:10-12`). **The residual is two named primitives,
  and `README.md` stated it more precisely than this bullet did:** a PQ-OPRF for the PSI, and
  **identifiable** abort, which authenticated garbling does not provide. Condition: each named with the
  browser-loadable library that would supply it, at the point where it is claimed.
- **Simulated quantum layers are simulated.** The ETSI control plane is standards-faithful over a
  simulated quantum layer, and every payload says so in-band.
- **GS QKD 014 mutual TLS is not implemented**, so SAE identity is a parameter rather than an
  authenticated fact. **Reclassified as a decision in Round 33, because the condition anyone would write
  for it is decoration.** Provisioning client certificates tomorrow would move nothing: `qkd/kme.py` is
  an in-process Python object, `api/` exposes no KME route, and mutual TLS is a transport property. The
  module's own `authentication_note()` already says it - "this in-process KME has no transport to attach
  that to". **Reopening condition: if the KME is ever exposed over HTTP, mTLS with the SAE identity taken
  from the client certificate goes in the SAME change.** The two must not be separable, because a
  reachable KME whose SAE identity is an unauthenticated parameter is worse than an in-process one that
  says so. Checkable by grep: a KME route in `api/` without mTLS is the failure.
- **Trusted relays are an assumption**, not a mechanism: a relay holds the key in plaintext and no
  cryptography here changes that.
- **Circuit privacy against the client (WS4(f)) is not achievable with the QOTP scheme implemented
  here**, and this is a property of the mechanism rather than a missing feature: the client can only
  decrypt by applying the circuit's action to its Pauli frame. Circuit privacy against the *server*
  (WS4(c)) is met for Clifford circuits and demonstrated; the two were split so one could be earned
  without the other being implied.
- **No phenotype exists in the genomics corpus.** 1000 Genomes is a reference panel, so nothing on
  that page can report a discrimination metric, and no supervised model can be trained from it. The
  page reports a distribution shift instead, which is what the data supports.

## CLOSED in Round 29, and this section was itself the thing that rolled forward (Round 23b)

Two items were recorded here as "known, verified and NOT fixed", in the present tense, in the section
whose stated purpose is that nothing deferred rolls forward silently. **Both had been fixed, and the
register was the last place still asserting them.** One of its sentences was flatly false against the
tree: it said `federated` is "absent from `web/src/lib/config.defaults.json`" when the key is present
and carries the browser overrides explicitly. That is worse than a stale number, because a reader
checking whether an item is open would have trusted it and stopped.

The lesson is narrow and worth keeping: a register of open items needs the same staleness check as any
other document. It is not self-maintaining just because maintaining it is its purpose.

**1. Browser federated hyperparameters - CLOSED.** `FederatedConfig` is exported by
`frontend_config()` and reaches `web/src/lib/config.defaults.json`, which carries the server values
(8 rounds, lr 0.05) alongside explicit `browser_rounds: 6`, `browser_lr: 0.15` and a
`browser_override_reason` string. The browser reads them from there rather than from literals, and CI
fails on a config-parity diff. The DIVERGENCE is unchanged and deliberate - a federated round has to
finish inside a page interaction - but it is now a declared override read from one source rather than
two numbers that happened to differ.

The residual this entry recorded - "`browser_rounds` and `browser_lr` are literals inside
`frontend_config()` rather than fields on `FederatedConfig`" - was **closed in Round 32**, and it is
worth noting why it took three rounds. It was recorded with a reason and **no condition that would
resolve it**, which fails this gate's first clause as well as its three-round clause, so nothing was
ever going to trigger it: an item with no condition cannot become due. The fix was two dataclass fields
and two lookups, smaller than the paragraph that deferred it.

**2. `qsdc_threshold` - CLOSED, by deletion rather than by justification.** The constant no longer
exists. `quantum_secure_direct_comm()` takes no threshold parameter and aborts on a loss-aware
secrecy capacity $`C_s = 1 - h(e) - g\,h(e_{\text{chk}})`$ with $`g = 10^{\,\text{loss\_dB}/10}`$, after Qi et al., *Light Sci.
Appl.* 8, 22 (2019), attributing the abort to the link budget where that is the cause. The 0.11 that
remains is `pp_threshold`, scoped to BB84/E91 post-processing where the Shor-Preskill bound is the
right reference, and the inert UI control that used to expose it was removed in Round 27.

**A third instance of the same 0.11, found in Round 29 and fixed there.**
`security_scoring.qber_secure_threshold = 0.11` awarded full eavesdropper-detection marks in both
scoring engines for any QBER below it - including the band [0.098106, 0.11) where this project's own
GLLP model returns zero secure key. The browser's fact display had been guarded against exactly this
and the score component had not, and `references/security-scoring-fact-check.md` already listed it
under defects fixed. Both engines now refuse full marks when the measured key is dead.

## Dated and dropped items, checked in Round 24

**ZeroGPU: DECIDED 2026-08-10, and the decision is not to wire it.** Round 22 set the condition as
"when the account unlocks, wire it or delete the Space and the `remote` tier together", and it must
not appear in a fifth deferred list unqualified. It appeared in five. The unlock is still pending -
the Space returns **HTTP 401** and the org space listing is empty - so waiting would produce a sixth.

The condition was framed around availability and the real question is architectural. **This demo's
stated property is that it computes privacy-preserving inference in the browser with zero VPS
compute.** A remote GPU inference tier does not extend that; it contradicts it. The number a REMOTE
badge would carry - "computed off this machine, timing includes network latency" - is the one claim
the public demo exists to avoid making. So the unlock date was never the blocker, and treating it as
one is what let this ride for five rounds.

Executed: the `remote` member is deleted from `ProvenanceBadge` (nothing set it, so no behaviour
changes), and `t3_large` is retained but documented as an intentionally empty taxonomy slot, because
the in-browser LLM genuinely is T3-shaped and simply is not a registry entry.
`spaces/qsh-inference/` is KEPT as reference source and is explicitly not on any roadmap - it is not
deleted because it is real work that predates this analysis and costs nothing to retain.

**Reopening condition, stated so this is a decision and not an omission:** wire it only if the demo
acquires a workload that genuinely cannot run client-side, and re-add the `remote` badge in the same
commit that first sets it.

The previous entry, kept for the record: the org page returned HTTP 404 and the Space HTTP 401 on
2026-08-09, the account-age unlock (~2026-09-01) had not happened, and the condition was recorded as
one command to re-check:

    curl -s -o /dev/null -w "%{http_code}\n" https://huggingface.co/api/spaces/Daemons-Q/qsh-inference

**A 401 is the blocker; a 200 is the decision point.** On 200, either wire the Space or delete it
together with the `remote` tier - a type member nothing sets is the same defect as a metric with no
reader, which this project treats as serious.

**EU AI Act Art. 50(2) - CLOSED as not-applicable. The date was right; my correction to it was
wrong, and that correction is retracted here.**

Round 24c rewrote this entry to say the recorded 2026-12-02 was "wrong" because Article 50 became
applicable 2 August 2026. Checked against the Official Journal text of Regulation (EU) 2026/1744:
**2026-12-02 is correct for this system.** The recital is explicit - "it is appropriate to introduce
a transitional period of four months for providers who have already placed their systems on the
market before the 2 August 2026" - and that transition applies specifically to the Article 50(2)
MARKING obligations. This demo predates 2 August 2026, so four months from that date is its
applicable deadline. Article 50 generally applies from 2026-08-02; 50(2) marking, for pre-existing
systems, from 2026-12-02. Both statements are true and the earlier entry had the right one.

What IS correct in the Round 24c rewrite: the Annex III deferral to 2027-12-02 does not touch
Article 50, and the C2PA-versus-in-band choice is not open because neither is needed. The obligation
was analysed and found **not to apply** regardless of date: the panel
emits 96 tokens (Transformers.js) or 160 (WebLLM), both under the Code of Practice's 200-token "very
short text" exception, so no marking layer is required and therefore no detection duty is triggered.
The full quoted chain is in [`ai-act-art50-gap-analysis.md`](ai-act-art50-gap-analysis.md), along
with the three standing constraints that would reopen it - exceeding 200 tokens, shipping generated
text inside a file container, or C2PA text bindings becoming implementable. C2PA is not a viable
route today: spec 2.4 defines text bindings but all 157 entries on the Conforming Products List are
still 2.2.

**Two items that fell off the backlog without a decision**, found by reading every plan file. Both
appeared in five consecutive plans and then simply vanished, which is the failure mode Round 22's
backlog gate was written to catch and did not:

- *The Zhang et al. QOT optics figure.* Deferred from Round 4 to Round 16, absent thereafter. What
  was built instead is `TwoPartyDiagram.tsx`, a data-driven sequence diagram that fills from live
  metrics. **Declined**: a static reproduction of a paper's optical bench would be a picture, while
  the diagram that exists shows the run that actually happened. The right citation lives in
  `references/`, not in a redrawn figure.
  *Reopens if* the QOT path ever runs against real optics rather than a simulation, because then the
  bench layout stops being someone else's picture and starts describing this project's own apparatus;
  or if the use-case canvas (`web/src/components/UseCaseCanvas.tsx`, labels in `web/src/lib/useCaseFlows.ts`)
  stops filling from live metrics, since the whole argument for declining is that the diagram which exists
  is the measured one. [Restated 2026-11-09, the owner's choice: the condition named `TwoPartyDiagram.tsx`,
  which Round 80 replaced with that canvas, so as written it could not fire.]
- *GitHub / Google Drive MCP interop.* Deferred with the reason "needs OAuth creds and outward-facing
  accounts that cannot be provisioned in an automated build", which is still true. **Declined**:
  filesystem MCP interop already demonstrates that the quantum-safe channel carries a real third-party
  MCP server, and a second connector would demonstrate the same property at the cost of credentials
  this project should not hold.
  *Reopens if* a third-party MCP server can be reached with **no credential this project should not
  hold** - an unauthenticated or read-only-public server - because the stated cost then goes to zero
  and the demonstration is strictly wider. It does **not** reopen because OAuth became easier; the
  objection is to holding the credentials, not to the effort of obtaining them.

Recorded as decisions so neither reappears as a silent omission, and both now carry the condition
that lets them fail the three-round rule. A decision with no reopening condition cannot be wrong -
it can only be permanent, which is the property this register exists to deny.

## Round 48: the finance page ran a model with its best feature switched off - written in Round 49


**This section is late, and the lateness is the first thing in it.** Round 48 shipped three commits
(`2d83b62`, `5aa444b`, `75b4cbf`), merged as `e192214`, and deployed - and wrote no register section,
no verification-log entry, and no checklist rows. The entire record layer was skipped. It is written
here in Round 49, marked as such in the heading, following the convention the log already uses to
separate the round a section is ABOUT from the round it was WRITTEN IN.

What that omission cost is in the Round 49 section below: every gate that could have noticed reads
the round number from this file, so a round that does not write here becomes invisible to all of
them at once.

### The finance QCNN was fed the wrong feature space

`web/public/data/finance/qcnn_weights.json` declares `input_space: "raw"` - its moments were fitted
by the trainer on the raw TSV - and the page fed it `paysim_sample.json`, whose rows are
StandardScaler output and say so in that file's own `scaling` field. The browser standardised
already-standardised data a second time, with a DIFFERENT scaler.

Measured through the browser's own `qcnnInferTrained`, comparing the array the page fed against the
array the artifact declares:

| | fed `samples` (as deployed) | fed the declared space |
|---|---|---|
| wire 0 (`amount`) tanh sd | **$`3.3 \times 10^{-5}`$** | **$`6.35 \times 10^{-1}`$** |
| range | [-0.99999992, -0.99982701] | [-0.99997923, 0.99150921] |
| saturated `\|tanh\| > 0.999` | 556 of 3200 | - |
| accuracy on the bundled labels | 0.8200 | 0.9125 |
| minority-class F1 | 0.7857 | 0.9041 |
| rows given a different class | - | **101 of 400 (25.25%)** |

The model's most informative input carried no information at all. Medical is correctly paired
(`zscore` declared, z-scores fed) and telecom is correct (`raw` declared, `clientIDS.ts` hands over a
genuinely raw row). Finance was the only mismatched pair, and nothing anywhere compared the two.

**Two different comparisons exist here and only one describes what a visitor saw.** The figures above
compare two arrays through one encoder. A second measurement - 69 of 400, 17.25%, accuracy 0.9875 -
compares `raw` against `zscore` on the SAME array, one array through two encoders, and describes a
different fix ("stop standardising") that the trainer's raw-fitted moments rule out. Both are true of
what they measure. Round 48's own commit said so and then wrote the superseded pair into two of the
three places it appears; Round 49 corrected those.

Neither figure is a generalisation estimate: the 400 rows are drawn from the artifact's own training
corpus, and the held-out numbers are on the card.

### The fix, and why the first version of it was the same defect

The payload now declares `feature_space` for the array it ships and `samples_by_space` for every
other, and consumers ask for the space they were trained on **by name**. The first version read
`input_space === "raw" ? rawRow : feats` - a silent default branch that would send an artifact
retrained into a third space to whichever array the `else` names, which is exactly how the defect
arose. A miss is now a refusal, not a fallback.

`samples` keeps its bytes: the distilled CKKS-linear model and the exact-linear SHAP panel are fitted
in that space. Verified rather than assumed - after regeneration `samples`, `labels`, `model`,
`provenance` and `names` are byte-identical.

### Three more things the page told a visitor

- **A short artifact returned "normal" instead of failing.** `quantumSim.ts` indexed `w.theta` with
  no length guard: `undefined` becomes NaN through cos/sin, `NaN > 0` is false, the argmax loop never
  advances, and the readout returns class 0 - which for telecom is the class named `normal`. A
  retrain changing the parameter count without changing the survivor set produces exactly it. It now
  throws, naming both counts.
- **A retired bound was cited as the source of a QBER fact** - "GLLP zero-key point 0.098106",
  removed from both languages in Rounds 45-46. The decoy bound's zero-key point is channel-dependent,
  so no constant replaces it; the fact names the mechanism instead.
- **One panel, two roundings** - `skr_per_pulse` at five decimals from Python and six from the
  browser. That fix reached three of four sites; the fourth is corrected in Round 49.

### A bound true only on an input range nobody wrote down

Two docstrings claimed the untrained QCNN's `predict_proba` "never exceeds 0.241, so it never crosses
the 0.5 boundary and returns class 0 for every input". Measured, 200 draws per cell, fixed circuit at
seed 0:

| inputs | nq=4 max | nq=8 max | crossings of 0.5 |
|---|---|---|---|
| uniform[0,1) | 0.2392 | 0.2304 | 0 / 200 |
| uniform[-1,1) | 0.2280 | **0.2737** | 0 / 200 |
| normal(0,1) | **0.9834** | **0.9122** | 18 / 200 and 20 / 200 |

It reproduces on uniform[0,1) - presumably what was drawn, and never stated - and is not robust even
inside bounded inputs. The conclusion survives; the recipe is now recorded beside it.

### Gates added

- `tests/test_the_encoder_receives_the_space_the_artifact_declares.py` measures the SYMPTOM rather
  than comparing labels: a wire carrying variance in the source must still carry it after the
  declared preprocessing. Scope globbed from `web/public/data/*/qcnn_weights*.json`.
- Its duplicate half was too weak on the first pass - it accepted a column merely being NAMED in
  `eda.columns`, which names every column by construction, so it could not have failed on anything.
  Recorded in the file rather than quietly tightened.
- `amount_zscore` equals `amount` to $`1.0 \times 10^{-5}`$ and nothing declared it, while the SHAP panel split that
  feature's attribution across both bars. `_eda` now computes duplicate pairs.
- The cross-language QCNN gate covered 4 of 6 artifacts from a hand-written list, on a branch named
  for file lists. Both omitted widths are visitor-selectable. Now globbed: ten comparisons.

## Round 49: the round that left no record, and the machinery that could not notice


Round 48 shipped and wrote nothing here. That is an omission; what makes it a defect is that **every
gate able to notice reads the round number out of this file.**

`tests/test_register_deadlines.py::_current_round()` takes `max()` over this register's `## Round N`
headings. `tests/test_the_log_has_an_entry_for_the_current_round.py` defines a second copy of that
function, reading the same file, and its own comment explains why: *"Deriving the round from the same
place both files do means this cannot disagree with the deadline gate about which round it is."*

That is true, and it is the blind spot. They cannot disagree with each other, and neither can
disagree with a register that stopped being written. Measured on the tip that shipped Round 48:
`_current_round()` returned **47**, so the log gate asked "does the log name round 47?" - it did -
and both went green with a whole round missing. The three obligations conditioned `by Round 48`
stayed pending for the same reason, since the deadline comparison is against that same number.

**The round is recoverable from git, which forgetting to write prose cannot change.** Every round
merges a branch named `roundN-...` and the merge subject records it.
`tests/test_the_register_records_every_round_that_shipped.py` compares the merged history against
this file and fails when this file lags. Verified against the actual failure rather than a
hypothetical: at `e192214` the history said **48** and this register said **47**, and the gate is red
there. It is seeded on the code, too - `_shipped_round` is asserted not to read the register, so a
refactor cannot quietly turn it into a third copy of the same blind spot.

A claim drafted for this round and withdrawn before it was written, recorded because it is the
failure mode the round is about: that the deadline scan reads only this register, leaving an
obligation in `references/` invisible. It does not. There are two deadline tests and the second scans
`_watched()` - tracked markdown under `docs/` AND `references/`. The scope was already right; only
the number it compares against came from a file a forgotten round fails to write.

### Round 48's fixes each reached one site short

Two instances, both found by re-measuring rather than re-reading, and both inside the commit that
described the defect class.

- **`skr_per_pulse` had a fourth emitter.** Round 48's "one panel, two roundings" fix moved
  `api/inference_service.py` from five decimals to six and reached three of four sites.
  `orchestration/stages.py` kept five - nine lines below its own satellite twin, which already used
  six - so the fibre orchestration path published 0.00198 for the quantity every other surface
  published as 0.001977. `tests/test_one_metric_has_one_rounding.py` now compares every metric name
  emitted from more than one site and requires one precision per name.
- **The corrected finance figures landed in one of three copies.** Round 48's commit stated that
  25.25% is the comparison describing what a visitor saw and that 17.25% describes a different fix -
  and then left 17.25% in `build_federated_samples.py` and `clientCompute.ts`, correcting only
  `realData.ts`.

The rounding gate over-fired on its first pass, matching `mean` and `sd` - per-column keys in two
unrelated EDA blocks that share an English word. The fix was to scope it to names published through a
metric channel, not to add them to the exception list: an exception list that absorbs a scoping error
is how it becomes a list of things people got tired of fixing.

### Calibration: the open measurement is closed, and the estimator was never the variable

**DEADLINE EXECUTED Round 49.** Round 46 conditioned the isotonic comparison and Round 48 did not run
it. It is run: `scripts/train/finance_calibration_ablation.py`, on the shipped split, reproducing
`models/metrics.json`'s AUROC (0.9525582593503528), AUPRC (0.12334101789973353) and uncalibrated
Brier (0.00150259) to every recorded digit. Full workings, every cell of every sweep including the
ones that do not support a clean reading: `references/finance-calibration-isotonic-vs-platt.md`.

**Two facts in the Round 46 paragraph are wrong, and the second one is not about the argument.**

The calibration set carries **801** positive events, not 2,321. 2,321 is the TEST split's count -
`models/metrics.json` records `positives_calibration: 801` one line above the sentence that says
2,321. Correcting a wrong denominator with a wrong numerator is the same defect at one remove.

And `fit_platt` is handed a **probability**, not a log-odds. Its map $`p = 1/(1 + e^{a s + b})`$ is linear
in `s`; 90% of the teacher's scores are below $`10^{-4}`$, so with `a = -7.8378` the map is constant to four
decimals across nine of ten deciles and returns **0.00090148** for all of them. Its entire output
support is [0.00090148, 0.695715] - it cannot express a risk below 1 in 1,109 for any input, on a
corpus whose base rate is 1 in 656. **That is where the +8.7% log-loss the record already reported
comes from**, and it was read for three rounds as a property of the base rate. The measured ECE says
the shipped calibrator is 2.83x WORSE than not calibrating at all.

`tests/test_calibration.py` could not have caught it: its fixture is a logit and the trainer's
argument is a probability, so the suite and the pipeline are each internally consistent about
different things.

**The comparison the register actually asked for.** Fitted on 710,969 cases / 801 events, scored on
the held-out 1,523,504 / 2,321:

| arm | Brier | log-loss | ECE (20 equal-frequency bins) | AUPRC |
|---|---|---|---|---|
| uncalibrated | 0.00150259 | 0.00965987 | **0.00064837** | 0.123341 |
| Platt as shipped | 0.00145433 | 0.01049835 | 0.00183223 | 0.123341 |
| Platt on `logit(s)` | **0.00142199** | **0.00818964** | 0.00078864 | 0.123341 |
| isotonic | 0.00142218 | 0.00820025 | 0.00077500 | **0.112125** |

ICML 2005's sentence holds at 710,969 cases in the exact form it is written - **as good as**. The
gap between isotonic and a correct Platt is $`1.9 \times 10^{-7}`$ of Brier. Note the column nobody predicted: the
UNCALIBRATED score has the best ECE of the four, and no calibrator improves it.

**Cases or events: the two sweeps disagree, and reporting only the one that answers cleanly would be
the failure this register keeps documenting.** Base rate is events over cases, so no sweep can pin
two quantities and vary the third; three sweeps pin one each, 20 draws per cell. Against the SHIPPED
arm the case count binds - pinning cases at 710,969 and cutting events 267-fold (801 to 3) never
flips the sign, while pinning events at 100 and cutting cases flips it between 10,000 and 30,000.
Against the CORRECT arm the event count binds, crossing over at **100-200 events**, two orders of
magnitude below the papers' CASE thresholds and already passed by 801. At the deployment base rate a
calibration set small enough for the published Platt regime holds one positive, and `fit_platt`
refuses a one-class set - so at 1 in 888 the two quantities are not separable at the small end at
all, which is a limit of the corpus rather than a finding.

**The recommendation is neither of the two on offer: keep Platt, and change what it is fed.**
Isotonic wins nothing that a corrected Platt does not also win, and it loses three things that are
not proper scoring rules. It is only WEAKLY monotone, so it collapsed 1,388,669 distinct scores to
138 and cost AUROC 0.00031674 and AUPRC 0.01121590 - **9.09% of the metric this project prints beside
its headline**, on a transform the record claims cannot move ranking at all. It emitted probability
exactly 0 on 464,176 test rows, one of them a real laundering transaction. And `Platt.as_dict()`
publishes two floats and a formula so the browser can reapply the identical map; 138 breakpoints are
not that.

**What is NOT done here, said rather than left to be discovered.** ~~The one-line argument fix is not
applied: it retrains the teacher and rewrites `models/`, and this round was scoped as a measurement.
So `models/metrics.json` and the `config.defaults.json` derived from it still carry the superseded
`why_not_isotonic` sentence~~ - **SUPERSEDED later in this same round: the fix WAS applied, the
teacher retrained, and both derived artifacts regenerated.** They now carry `on_logit: true`, the
log-odds `formula` string, `logit_clip_eps`, and `a = -0.5853491088584304` /
`b = 1.6417462922842536`, reproducing the ablation's predicted `-0.58535` / `1.64175` to five
figures. The struck text stands rather than being deleted because the doctrine in the rest of this
sentence is still right and was followed to the letter: the derived copies were never hand-patched,
the generator was corrected and the artifacts re-derived from it. They are deliberately NOT
hand-patched - the generator (`src/qsh/models/calibration.py`) is corrected instead, because a
hand-edited generated artifact is a defect with a timer on it. **ONE CLAUSE OF THAT DOCTRINE IS
WRONG AND WAS MEASURED WRONG WHILE APPLYING IT:** `scripts/check_generated_prose.py` does NOT exist
for exactly that reason in this case, because it cannot see this field at all - it does not descend
into nested dicts, the calibration block reaches `record_metrics` through a `**splat` whose AST key
node is `None`, and its trainer glob never reads `calibration.py`. The gate exited 0 throughout
while `models/metrics.json` carried a `does_not_move_ranking` its generator no longer emitted. The
config-parity gate is no help either - it compares the two DERIVED copies to each other, so it stays
green while both are stale together. **Nothing in CI would have caught a skipped retrain.** One
visitor-facing copy WAS corrected, because it was false on its own terms rather than merely stale:
`web/src/components/ModelPanel.tsx` still told visitors this calibration set "is inside the range
where the published comparison puts Platt ahead" - the claim Round 46 refuted, in a file Round 46's
correction never reached. That is Round 48's "landed in one of three copies" defect, found again in
the paragraph that documented it.
## Round 50: one column explained the gap, and the round's own claims needed correcting three times


Round 49 shipped a model and a claim about it. The model was invisible - it had never been deployed -
and the claim was wrong about someone else's work. Both are fixed, and the corrections came from
measurement rather than from re-reading.

### DP7 discharged after sixteen rounds, and the walk found what it was for

The demo box had been left on the Round-48 branch, so Round 49's entire output - including a published
model - reached no visitor. `scripts/deploy_demo.sh --return-to-main` puts it on `main` at `f555a89`.
Measured before and after from the served bundle: `index-CvOb630D.js` carried Round 48's `input_space`
and zero occurrences of `telecom_ids.nidd`; `index-Dxu788k6.js` carries the model, the pin and the
attribution. All ten pages walked - no `NaN`, no `undefined`, no duplicate headings - and the 5G-NIDD
model reproduced its recorded metric client-side across all 16,379 published rows at `|delta| 0.00e+0`.

### The 5G-NIDD claim was overstated, and the cause is one column

Round 49 wrote that the published 99.6-99.7% figures are "an anchor rather than a target" and that "it
is not established that those papers dropped `Unnamed: 0`". Neither sentence had been checked, and
leakage-aware work on this corpus exists - three papers, now cited in
`references/5g-nidd-metric-profile.md`.

Measured instead of argued. Binary benign-vs-attack scores **0.7630** against the 9-class **0.7608**,
so the multiclass structure costs nothing and the whole error budget is one pair: Benign/UDPFlood,
23.7% of the test split, with all seven other classes contributing 0.23%. [Corrected in Round 86: `IdleTime` is a per-file label; see the correction at the top of `references/5g-nidd-metric-profile.md`.] The cause is **`IdleTime`**,
a flow statistic the release's `Combined.csv` export does not carry and its
`BTS1_BTS2_fields_preserved.csv` does. Refitted on the wide export with every identifier and host
fingerprint dropped: **accuracy 0.982897, macro F1 0.995019**, Benign recall 0.5345 -> **1.0000**,
residual error 1.71% and all of it in one direction. Republished at revision `a3cbe059`.

So the published range is reachable **without leakage of any kind**, and Round 49 read a 24-point gap
as evidence about other people's methods when the larger part of it was its own choice of export. The
identifier finding stands on its own - four row counters still move the configuration to 0.9997 - but
it does not explain anyone else's numbers.

### Three of this round's own claims were wrong, and each was caught by checking rather than by review

Recorded because the pattern matters more than the individual figures:

1. **The leak reproduced itself inside the investigation.** The first wide fit returned 0.9997 and was
   briefly taken as confirmation. The drop list named `SrcId`, `Rank`, `Seq` and `Offset` but not
   `Unnamed: 0`. Caught only because 0.9997 was suspiciously identical to Round 49's counterfactual,
   then confirmed with a deliberate control.
2. **"The other five new columns each score AUC 0.5000" was false.** `Dir` scores 0.9811 and `TcpOpt`
   0.9433, both above this project's own leak threshold. The true statement is that they are
   *redundant*, not empty - dropping all six costs 0.2219 against 0.2213 for `IdleTime` alone. That
   claim had reached five places before it was corrected.
3. **The proposed explanation for the surviving metric inversion was wrong.** It was written that a
   small class drags the macro mean down; ICMPFlood scores 1.0000 and *lifts* it. The mechanism is
   unchanged from before the refit - Benign and UDPFlood carry 77% of rows, so accuracy is dominated
   by the only pair that confuses while the macro is carried by seven classes at 0.9999 or better.

The inversion itself **persists** and the record says so: macro F1 0.9950 above accuracy 0.9829. What
changed is its size, from 0.1655 to 0.0121. It was not fixed and is not described as fixed.

### Six models explained their own metrics to nobody

`metric_note` reached the browser inside `config.defaults.json` and had no render path in `web/src/`.
Six records carry one. The consequence was live: the companion row's caption was the hardcoded string
"companion - shown so the gap is visible", which asserts the aggregate is the flattering figure -
false of `telecom_ids.nidd`, whose macro F1 sits above its accuracy. The one model that needed the
caveat was the one whose caption contradicted it, while the note explaining it was invisible. The
caption is now derived from the two values it captions.

### Stale figures, and one that was printing the trivial predictor as a score

`README.md` reported medical student accuracy as 0.730769. That is the artifact's own
`majority_baseline`; the accuracy is 0.769231. Two more were superseded retrains (0.864865 ->
0.904348, 0.333709 -> 0.376130), and two derived figures moved with them - the all-positive ratio is
9.6x not 9.3x, and "19x" described the prevalence ratio, not the F1 ratio, which is 6.1x. The whole
sentence was duplicated verbatim in `docs/verification-log.md` and stale in both; the copy is removed
rather than corrected twice.

`DATA_LICENSES.md` claimed "the rules now state a licence reason per file". Four of eight reference-PDF
rules still exclude on size, and `.gitignore`'s own comments say so - two tracked files contradicting
each other about which rule is in force. Also corrected: "every PDF under `references/` is handed to
anyone who clones" is false of a working checkout, where 7 of 11 are tracked.

### The checklist had a duplicate this project's own row forbids

`DP8`, added in Round 49, restated `DP7`'s second clause with the same command and the same failure
history - in the same table as `RT10`, "No two checklist rows assert the same thing in different
words". Removed. `CS12`'s rationale claimed `CS1` reads the source when `CS1` says "read the network
panel, not the code"; `QK3` wrote the bare `skr` this file retracts twice. Fourteen rows added for
gaps the standing request names and the file genuinely lacked, each verified absent first. Recount
with the file's own regex: **449 rows, 53 prefixes, zero duplicate IDs** - and Round 49's report of
"377 rows, 40 prefixes" was wrong, from a narrower regex than the file documents.

## Round 51: the caption swapped one wrong claim for another, and the plot could not be drawn honestly


### The second walk, performed

Round 50 recorded a walk as owed because its own walk observed the pre-retrain model. Done, on
`index-CYDapC47.js` at `62e6b79` - the content that merged as `9adcdf0` - with **all five pipelines
RUN to completion**, which Round 50 could not claim. Every published model reproduced its recorded
metric in-tab: finance gbm and student, medical resnet18/resnet50/student, satellite telemanom/opssat/
opssat_student, telecom qml and nidd. No `NaN`, no duplicate headings, no `[object Object]` anywhere.

`encrypted_agreement` is 1 on finance (400/400) and medical, and **0.8 on genomics** - which is not a
defect and the run log says why: five of thirty rows flip, seven of the thirty are scored IDENTICALLY
across classes by the plaintext model, the widest plaintext margin among the flipped rows is
**$`0.000 \times 10^{0}`$**, and over the 23 rows the model actually decides agreement is 1. Max CKKS error $`8.277 \times 10^{-10}`$.
The encryption broke ties; it did not disagree. **Recorded as still-open**: the metric row renders a
bare 0.8 beside 1.0 elsewhere and the sentence that makes it readable lives in the log, which is the
same defect class as `metric_note` rendering nowhere.

### Round 50's fix was wrong in a new way, and the deploy is what showed it

Round 50 replaced a hardcoded companion caption - "shown so the gap is visible", asserting the
companion is always the flattering figure - with one derived from the values. Deriving the direction
was right; attaching an interpretation to it was not.

`medical_fl.resnet18` renders `auc` 0.9147 as its declared metric and `accuracy` 0.8654 as the
companion, and the caption announced the accuracy as "the pessimistic figure, not the flattering one".
AUC is rank-based, accuracy threshold-based; on an imbalanced split AUC sits above accuracy by
construction. That model's own `metric_note` - made visible by the same round - says *"Do not read the
accuracy against the AUC baseline"*, so the caption contradicted the caveat it existed to reveal.

The caption now states the relation and stops. **Three rounds, three forms of one defect**: a
hardcoded claim, a derived claim that over-reached, a stated relation. What recurred was asserting an
interpretation the code had not checked.

### The requested prior-research plot cannot be drawn honestly, and that is the finding

The standing request asks for prior-research accuracy on the private-inference plots, and Round 50
wrote `RD14` demanding one. Measured before building: **not one published model has a baseline whose
metric lives on its chart's axis.** Medical's baseline is an AUC against a per-class-F1 chart; finance,
satellite and medical-student are F1 / F0.5 / AUC-PR against a precision axis. The single pairing that
would map - `telecom_ids.nidd`, macro F1 on a macro-F1 chart - has `baseline: null` by design.

So the line would be wrong on all five that have a baseline and correct only on the one that does not.
0.901 on an F1 axis is the right numeric range and the wrong quantity, and a chart gives the reader no
column header to check it against. Not built. `RD14` is rewritten from "must be plotted" to "shown
beside the metric it measures, and NOT drawn on a foreign axis", and a gate pins the mapping so a
changed metric or plot pairing forces the question to be re-answered rather than inherited. It also
asserts on the code that `VerificationChart` never reads `metric.baseline` - two fields share that
name, the registry's being prior research and `ModelEvalResult`'s the trivial predictor.

### Opset 0 is not an opset

`graph_opset` returned 0 for "no default-domain opset", which is the tree-ensemble case by
construction, so `finance_aml.gbm` and `telecom_ids.nidd` both published `export.opset: 0` to
visitors. `None` now means absent and the row disappears. Re-derived from the shipped graphs rather
than retrained; re-serialising `metrics.json` changed exactly the two intended lines.

### DP7 not discharged

The return-to-main deploy was blocked by a local permission control. The served content is the merged
tree, so nothing a visitor sees is stale - what is wrong is the box's branch pointer. Recorded here
rather than left to be discovered, and it carries to Round 52.

### Four published models were distributing work whose licence conditions were unmet

Found while checking dataset commercial-use eligibility, which is a different question and is how it
surfaced at all. Two corpora sit under licences that REQUIRE attribution and carried an empty credit
line:

| corpus | licence | published models affected |
|---|---|---|
| ESA Anomaly Dataset (ESA-ADB) | **CC-BY-3.0-IGO** | `satellite_comms.telemanom`, `satellite_comms.student` |
| IBM AMLworld HI-Small | **CDLA-Sharing-1.0** | `finance_aml.gbm`, `finance_aml.student` |

All four are live on the Hub, so this is an unmet condition on distributed artifacts rather than an
untidy record. **The two clauses are not the same thing and the fix should not blur them**: CC BY 3.0
IGO is an author-credit requirement; CDLA-Sharing-1.0 section 3.1 is a notices-must-travel
requirement. Both warrant the credit line; only the first is credit in the CC sense, and describing
CDLA as an attribution licence would be over-claiming in the opposite direction from the original
defect.

**This is the EIGHTH instance of one defect class, and the seventh was the fix that caused it.**
Round 49 added `DatasetSpec.attribution` and backfilled what it called "all four CC BY corpora in the
same commit", explicitly reasoning that adding it for one corpus is this project's most-repeated
mistake. It matched on the literal string `CC-BY-4.0`. The two corpora whose licences are SPELLED
differently - `CC-BY-3.0-IGO` and `CDLA-Sharing-1.0` - are exactly the two it missed. They then stayed
missed for two rounds because every other corpus was correct, so no page looked wrong and no gate
fired.

`tests/test_every_attribution_licence_carries_its_credit.py` matches the licence FAMILY (`CC-BY`,
`CC BY`, `CDLA-SHARING`) instead of a literal, so a corpus added tomorrow under `CC-BY-SA-4.0` or any
IGO port is in scope the day it lands. CC0 and public-domain are explicitly waived, so the gate's
silence about them is a recorded decision rather than an oversight. Seeded both ways.

**A second finding, which explains how the ESA-ADB gap was possible.** The CC BY 3.0 IGO term appears
on the Zenodo landing page and is ABSENT from Zenodo's REST metadata, which returns no licence field
at all. An API-only adjudication reads this corpus as unlicensed - the same failure shape as Round
47's 5G-NIDD error, where a mirror's silence was read as the source's silence. Recorded on the model
card so the next reader does not repeat it.

**Why each licence bites, read at source rather than summarised - and the two reasons are different.**

*CC BY 3.0 IGO* requires keeping copyright notices intact and providing "any attributions that the
Licensor indicates", the title, and the URI where practicable. It reaches adaptations, so
`satellite_comms`'s `eval_sample.json` - real ESA-ADB channels resampled to 60s and z-scored - is
covered as an adaptation of the Work.

*CDLA-Sharing-1.0* is narrower and the narrowness is the point. Section 3.1(c) requires preserving
"all credit or attribution to the Data Provider(s)" and 3.3 requires the licence name or a hyperlink
to travel - but **section 3.5 exempts Results, the outputs of computational analysis**. Trained
weights are a Result. So the obligation does NOT attach to `finance_aml.gbm` because a model was
trained on AMLworld; it attaches because its `eval_sample.json` ships **8,192 row-level records** of
the corpus, described in its own provenance as "unmodified rows of the published corpus, carrying the
engineered features". Row-level derived columns are Enhanced Data under 3.1, not a Result under 3.5.

That distinction is worth holding precisely in both directions. Overstating it - calling CDLA an
author-credit licence - would be the mirror of the original defect. Understating it, by reading 3.5 as
covering anything a model touches, would have concluded no credit was owed at all and left the
condition unmet.

**The registry fix alone does not discharge the condition.** Hub cards are generated, so the credit
reaches the published artifact only on a republish. Fixing the record and not republishing would leave
four uncredited artifacts and a repository that believes otherwise - which is the failure this round
is about, one layer up.

## Round 52: the credit reached the artifact, and two gates were wider than the drifts they watched


Round 51 put the missing attribution in the registry and the browser. That did not discharge either
licence, because Hub model cards are GENERATED - the credit reaches the published artifact only on a
republish, and the published artifact is what a recipient receives. Four models republished and each
verified by fetching its card back from the Hub at the new pin rather than reading the local file:
`satellite_comms.telemanom` `22b4cd0e`, `satellite_comms.student` `fb7542b9`, `finance_aml.gbm`
`b35b4cbb`, `finance_aml.student` `475b160d`. One attribution line each.

### Two fact-check findings closed, and both were mis-stated by the sweep that raised them

**The QRNG entropy figure was measuring the extractor.** `simulator.py` passed post-Toeplitz output
to `health_suite` while `raw` sat two lines above. The reported symptom - "a broken source passes" -
is FALSE and re-deriving it is what showed that: `passed` correctly stays True for a merely biased
source either way, because SP 800-90B's continuous tests catch a stuck source, not a skewed one.
The real defect is the estimate. A p(1)=0.90 source has raw min-entropy **0.1472** bit/bit and read
**0.9806** after conditioning, against **0.9892** for a fair source - a badly biased source and a
healthy one a hundredth of a bit apart, because an extractor produces near-uniform output by
construction. That is also why it survived: on the data this project generates the two readings are
indistinguishable, so nothing looked wrong.

**`FiniteKeyParams` still carried the retired intensities**, 0.5 / 0.1 against the shipped
0.3416 / 0.1417 - the sibling of a fix `QKDParams` took in Round 47, unfollowed for four rounds. The
reported downstream consequences were re-derived and **the repository was already right**: the
positive-key threshold measures $`3.84 \times 10^{7}`$ pulses at the retired pair and $`1.40 \times 10^{7}`$ at the shipped one,
matching what Round 47 recorded. The sweep's "42,448 against 143,645" is a sifted-bit figure, a
different quantity from the pulse counts the docs quote. Nothing downstream needed changing, which is
precisely why re-deriving before correcting is the rule - a plausible correction to a correct number
is still a regression.

### The pattern worth keeping: two gates with tolerances wider than the drift

The refuted-band test constructs `FiniteKeyParams()` bare and asserts the positive-key threshold
falls in $`5 \times 10^{6}`$ to $`2 \times 10^{8}`$. **Both intensity pairs land inside that band.** So the gate sitting exactly where
the drift happens was green on the defect and green on the fix alike. The replacement asserts the
SOURCE of the default - an identity, with no tolerance to hide in - and checks `default_factory`
rather than the value, so a literal that happens to equal the config today still fails.

**And the first gate written for the QRNG fix had the same shape of hole.** It checked
`"raw=raw" in inspect.getsource(...)`. Seeded by reverting the call site, it stayed GREEN - because
the comment explaining why `raw=raw` is load-bearing sits directly above the call and contains the
string. A gate matching its own explanatory comment passes for the wrong reason. It now parses the
call with `ast` and checks the keyword set; re-seeded with the comment deliberately left in place, it
fires.

### Licence precision, read at source

CC BY 3.0 IGO reaches adaptations, so the satellite `eval_sample.json` - real ESA-ADB channels
resampled to 60s and z-scored - is covered. CDLA-Sharing-1.0 **section 3.5 exempts Results**, so
trained weights alone would owe nothing; the obligation attaches because the finance
`eval_sample.json` ships 8,192 row-level records its own provenance calls "unmodified rows of the
published corpus", which is Enhanced Data under 3.1. Read at cdla.dev rather than summarised, because
calling CDLA an author-credit licence would be the mirror of the original defect.

Also recorded: ESA-ADB's CC BY 3.0 IGO term is on its Zenodo landing page and ABSENT from Zenodo's
REST metadata, so an API-only adjudication reads the corpus as unlicensed. That is how it went
uncredited, and it is the same shape as reading a mirror's silence as the source's silence.

## Rounds 53-54: the four pipelines, and a fix that reached the one language that does not ship


Round 52 recorded that only finance had been driven to completion. All five pipelines have now been
run end to end on the deployed site with every published model re-scored in-tab and passing. Four
fact-check findings closed and three left open with reasons.

### E91 confused a visibility with an error probability, in FOUR places

`v_eff = visibility * (1 - e)`. A channel that flips a bit with probability `e` has visibility
`(1 - 2e)`: visibility spans [-1, 1] of correlation, an error probability spans [0, 1/2] of QBER, and
the factor of two between them was missing. QBER understated by **24.8%**, always in the demo's
favour. At the shipped 50 km channel the corrected form gives 0.029744 and independent composition
`q_V + e - 2*q_V*e` gives 0.029744 - agreeing to **0.000%**, exactly rather than to first order,
which is what makes it a correction and not a choice between models.

**Round 53 fixed `qkd/e91.py` and nothing else. This demo is CLIENT-SIDE ONLY, so the copy it fixed
is the one no visitor executes and the two it missed are the ones that render** - ninth instance of
one fix reaching one language, committed by the round that was closing a fact-check about that exact
defect class.

**And the fourth copy was in the checker.** `web/scripts/check_qkd.mjs` asserts the CHSH-Werner
identity as `2*sqrt(2)*V*(1-e)`. It carried the same confusion, so it was ASSERTING the bug, and it
stayed green for as long as every implementation was wrong in the same way. It only went red once the
implementations were right - which is the useful diagnostic and the reason a checker that shares a
derivation with the thing it checks is worth suspecting.

### The cross-language gate had collected the evidence and never looked at it

`tests/test_the_browser_computes_the_bound_the_page_names.py` already exported `e91Qbers` from the
browser and asserted nothing on them; its docstring said "E91 is left alone", which was true of the
secure-fraction FORM and had quietly come to cover the QBER too.

Closing it needed one more decision. The browser SAMPLES its reported `qber` (`e0 + std * gauss(u)`)
while Python returns the analytic value, so comparing them is comparing two different quantities. At
this demo's ~2,500 sifted pairs the shot noise is sigma ~ 0.0034 against a bug of 0.0074 - **a
5-sigma statistical gate would have put the bug at -2.17 sigma and passed it.** So `e91()` now
returns `e0`, the model error rate the bound already uses, and the gate asserts an identity at $`10^{-9}`$
with no statistical slack. Seeded by restoring the bug in both browser copies: it fires with the exact
figures, 0.022372 against 0.029744.

### Also closed, and two corrections to this project's own record

`decoy_reference.py` asserted its own outputs as the paper's: $`R/\eta \approx 0.11`$ and $`R/\eta^2 \approx 0.15`$ appear
nowhere in Ma et al.'s prose, and the module reached them by passing `q_sift=1.0` while the paper
introduces the figure those curves come from with "where q = 1/2 with standard BB84". Deliberately NOT
resolved then - deciding it needs values read off a plotted figure - and the docstring carried that
status instead of the claim. [Resolved 2026-11-08, "Round 86, 2026-11-08" below.]

`export.opset` does NOT still render 0; that sentence was written in the Round 52 log from a Round 50
note rather than from the page. It renders 17 for `telecom_ids.qml` and is correctly OMITTED for the
two tree ensembles, which carry no default-domain opset. Closed as a side effect of the Round 50
retrain, recorded as such rather than claimed as a fix.

`runs_encrypted=True` is on **six** specs and `model-choice-vs-2026-practice.md` said five - while its
next paragraph says the sixth was being added in that same round, so the document contradicted itself.
Annotated rather than rewritten, because the pre-closure count is the finding.

## Round 55: the reference line could never draw, and the gate checked the mechanism not the outcome


Round 54 drew `MetricSpec.baseline` as a reference line on the per-class-F1 chart and gated it: the
value must come from `spec.metric.baseline`, never from `res.baseline` (the trivial predictor). Both
assertions were true. **Measured on the deployed site, the line rendered nowhere.**

The reason is structural rather than a wiring slip. Every model carrying a published baseline plots
as a **PR curve** - finance 0.6323, medical 0.901/0.857, satellite 0.968/0.979 - and every model that
plots **per-class F1** is a telecom multiclass model whose baseline is deliberately `null`. The
intersection of "has a baseline" and "draws that chart" was **empty**, and nothing noticed because the
gate tested the MECHANISM (which field is read) and not the OUTCOME (whether anything appears).

**Moving it to the PR-curve branch would have been worse.** That y-axis is PRECISION, and a
`minority_class_f1` of 0.6323 is not a precision value. A horizontal line there compares an F1 against
a precision - the same category error as drawing the trivial predictor as prior research, which the
gate for that field exists to prevent. The fix was not to relocate the line but to stop drawing a
line at all.

`MeasuredAgainstPublished` gives the comparison its own axis, where both bars are the same quantity by
construction and the metric is named on the figure. **Seven models render it**: finance gbm, three
medical, and three satellite. The gate now asserts REACHABILITY - at least one shipped model must have
both a published baseline and a measured value under the same declared metric - so a comparison
nobody can see fails rather than passes.

### The calibration diagram was verified on the deploy, and it works

Round 51 added it and it had never been seen by a visitor. Confirmed rendering on both branches:
"Calibration of `finance_aml.gbm`: mean p(positive) against the frequency..." and "Calibration of
`telecom_ids.qml`: mean winning-class confidence against the frequency...". Binary bins p(positive),
multi-class bins winning-class confidence, and the forecast branch has none because a regression has
no probability to calibrate.

Also settled by reading rather than building: the per-row prediction-vs-label scatter is not missing
work. It was considered and declined, with the reason recorded in the type - "a prediction-versus-label
scatter for a classifier is a confusion matrix drawn badly, the y-axis is categorical". The reliability
diagram is the instrument that answers the same question honestly.

### A range heading loses its upper bound

`## Rounds 53-54` parses as **53** under `^##+ Rounds? (\d+)`, which both round-readers use. With
Round 54 merged, the register read 53 against a git history of 54 and
`test_the_register_records_every_round_that_shipped` went red - correctly, and for a reason that has
nothing to do with the round's content. Recorded because the range form is used elsewhere in this file
and will do it again.


## Round 56: the standing requirements, each with its evidence and its gap

The standing request asks for a list of what is done, what is pending, and what is a concern. This is
that list, built from measurement rather than from recollection. Row counts are from the gitignored
checklist; every "verified" line names how it was checked.

### Covered, with the evidence

| requirement | covering rows | evidence |
|---|---|---|
| The workflow loop: local -> push -> CI -> box pull -> Docker rebuild -> public URL -> repeat | **`RT0`-`RT9`**, an ORDERED loop; `RT9` is the branch back | `RT1` local gate before push, `RT3` CI green on the PUSHED head, `RT5` image REBUILT not reused, `RT6` bundle filename changed, `RT7` public URL with cache-bust |
| Client-side-only inference | 17 `CS` rows | `CS1` zero `/api/` requests, `CS2` `/api/*` returns 404 `text/plain` (measured), `CS4` `crossOriginIsolated`, `CS12` zero POSTs on the wire, `CS15` npm crypto deps checked for archival |
| 2D plots per vertical | 21 `RD` rows | all five payloads served, 8192/569/307/3200/529 points, each with licence, attribution, provenance and named axes |
| QCNN | 36 `QC`/`QR` rows | cross-language parity to $`2.4 \times 10^{-7}`$; `QC18` carries the WDBC literature comparison |
| Published HF models | 32 `HF`/`PM`/`MS` rows | `HF15` added this round: the DEPLOYED bundle must carry the new pins |
| Page content, terminology, numbers, buttons, duplicates | 43 `RG`/`SW`/`UX`/`MN` rows | ten pages walked; zero bad tokens, zero duplicate headings, zero unnamed buttons, zero CJK |
| Dataset licence and commercial use | 15 `L`/`DL`/`CP`/`T` rows | 7 tracked reference PDFs each with an explicit redistribution grant, adjudicated per file at primary source; 4 excluded and gitignored; gate derives its corpus from `git ls-files` |

### Open, with what is actually missing

| item | state | what would close it |
|---|---|---|
| **Mobile layout** | **UNMEASURED.** The automation here resizes the OS window without moving the viewport - `innerWidth` stays 1280, `outerWidth` reads 0 | CDP device emulation, then assert zero horizontal overflow and WCAG 2.2 AA 2.5.8 tap targets at $`24 \times 24`$ CSS px. `UX12` |
| **WebGPU node placement** | **UNMEASURED.** The badge reports an accepted adapter, not per-node assignment; ORT 1.27.0's op registry is not enumerable from the shipped bundle | `endProfiling()` or `logSeverityLevel: 1`, plus a THIRD badge state - two cannot express a partial answer. `CS17` |
| **Telecom's separability estimator** | **UNDETERMINED and recorded as such.** Its four readings are 0.9798 / 0.9915 / 0.9925 / 1.0000; every plausible estimator lands inside any usable band | Nothing can fix this by tolerance. Either state the estimator in the payload or accept it. `RD22` skips with the reason |
| **QSDC finite-size certification** | Working as designed and the design is now honest: at the demo's 74-byte telemetry no block can be certified | Nothing to fix. `QS13` records the crossovers - 32 KB on fibre, 4 MB on the downlink |
| **JupyterLite / marimo / pyvista-wasm** | DECLINED with reopening conditions, re-verified 2026-12-04 against the Pyodide 314.0.8 lockfile (357 packages, no CKKS/MPC/ONNX; first verified 2026-08-22 against 314.0.5) | `DC8`; the `pyvista-wasm` "does not exist" reasoning was WITHDRAWN this round - it exists and is by a PyVista core maintainer |

### The concern worth stating above the others

Every defect this round was **one copy of several**: a formula corrected in one of two call sites in
one file, a lesson applied to one of two primitives in one gate, a licence downgrade reaching three
of four surfaces, a health fix reaching one of two languages, a caption written for one payload and
inherited by two more. **Three of those were fixes I made in this same session**, which is the part
that matters: the defect is not carelessness about the first copy, it is that nothing enumerates the
copies. The gates added this round enumerate rather than list - note fields from the config, row IDs
from the file, combiner branches from the exporter - because a hand-written list is maintained by the
same person who forgot the second copy.


## Round 58: two comparisons that measured different things, and public text that claimed more than the demo does

An independent check of the public text (2026-10-06) listed ten issues and changed nothing. A survey
of all ten routes of the deployed demo on 2026-10-23 confirmed them and found more. Every item below
was re-read at its primary source before it was changed; copies of the sources were kept for the
session. Nothing was changed on the strength of a secondary write-up.

### Retired from every surface

| what | why it was not a measurement | where it reached a visitor |
|---|---|---|
| Overview card "~1.32 Rate-1 QFHE ciphertext/plaintext ratio vs ~1483x for classical CKKS", and the `qsmpc_ct_pt_ratio` constant behind it | 1.32 divided bytes of a CLASSICALLY SIMULATED $`2^n`$-amplitude state vector; a quantum ciphertext has no size in bytes. It is not in the paper it was attributed to: Chardouvelis, Doettling and Malavolta (TCC 2021) report no concrete figure, and their "rate 1" is an asymptotic limit under quantum LWE. 1483 was CKKS bytes over about 34 inputs, i.e. slot utilisation (about 12x at full packing; Cheon, Kim, Kim and Song, ASIACRYPT 2017). Classical FHE reaches rate 1 as well (Gentry and Halevi, TCC 2019; Brakerski, Doettling, Garg and Malavolta, TCC 2019) | the landing page |
| The 0-10 "quantum advantage" score, its tier, interpretation and log line | it divided the same mismatched byte and qubit ratios, divided a real CKKS plus garbled-circuit latency by an 8-qubit simulation, and multiplied by 1.5 for a security label the run does not achieve. Three runs printed 5794x, 8163x and 9610x "faster" | /orchestration log, every inference page's panel and log, a diagram label, the in-browser agent's prompt context, /usecases, README, and the Python stage metric. The Python module is kept and called from nowhere, as the composite was in Round 22 |
| The QSMPC-FHE row's ct/pt cell | the last place the two ratios sat side by side | the benchmark table, now a dash |

### Corrected

| item | was | is | source |
|---|---|---|---|
| E91 security facts | the QBER row said "two-intensity decoy-state bound ... aborts above 0.11" on an E91 run, because the protocol test was declared inside a branch the row could not see | Werner-model error rate; device-dependent rate reaches zero at 0.0981 ($`f = 1.16`$); a device-independent analysis would need S > 2.424, i.e. Q < 0.0715 | Acin et al., Phys. Rev. Lett. 98, 230501 (2007); Ma, Fung and Lo, Phys. Rev. A 76, 012307 (2007) |
| E91 model error rate | not exposed, so the relation $`S = 2\sqrt{2}\,(1 - 2e_0)`$ could only be checked against the 2-dp SAMPLED QBER, from which two of three reported rows do not reproduce | `e91_model_qber` at both E91 sites (fibre and satellite) | the simulator's own model |
| QKD rows of the security-posture table | "measured", under "what this run measured", with "The bits are real" | kind "simulated"; the browser's `bb84()` returns a count, never key bytes (checklist SC2) | code |
| Demo banner | silent about QKD; the simulated label sat at the bottom of two pages and in hover text | every page says the quantum channel (QKD, QSDC) is simulated | code |
| "information-theoretic" | unqualified | "as a scheme" (quantum one-time pad, given a uniform pad); the demo seeds the pad, so no run here is information-theoretically secure | Ambainis, Mosca, Tapp and de Wolf, FOCS 2000 |
| Agent prompt on SPA navigation | `useState(defaultPrompt)` read its prop once: Finance then Medical in the nav kept the AML question | reset on use-case change | reproduced by a nav click, not by a fresh URL |
| Validations "mix QKD key" | described a fixed 32-byte constant as a QKD key | "mix fixed QKD-domain constant" | `clientMcp.ts`, `mcp_demo` |
| Novelty sentence, three copies | "then QKD-derived key material" | "then a simulated QKD link (it yields a key length, not key bytes)", identical in README, Value and the technical report | code |
| Market-size figures | README top, a Value-page table and notes, a line on every use-case page, two quotes in the verification records | removed; the project's public material carries none | policy |
| Overview subtitle | "validated for finance, healthcare, genomics and telecom/defence" | "demonstrated on ... and satellite use cases, with the quantum channel simulated" | the page's own "simulated, not hardware-validated" note |
| BSI attribution | QKD as a hybrid add-on "per BSI", "on BSI's authority" | the add-on is this project's choice. TR-02102-1 v2026-01 section 2.1 (p.29) does not recommend QKD; section 2.2 recommends a quantum-safe plus CLASSICAL hybrid and does not mention QKD | BSI TR-02102-1 v2026-01 |
| NSA | a "2027 procurement mandate"; "QKD non-recommended standalone"; a quote attributed to the FAQ | national security systems only; CNSSP 15: new acquisitions 2027-01-01, phase-out 2030-12-31, all use 2031-12-31; the FAQ answers "No" to QKD for NSS; "does not support the usage of QKD or QC" is from the Post-Quantum Cybersecurity Resources page | CNSA 2.0 and Quantum Computing FAQ Ver. 2.2 (October 2026); CNSSP 15 |
| CNSA 2.0 eligibility | "position bids for CNSA 2.0 / FIPS-aligned procurement"; a sidebar badge; "be compliant before bids" | the defaults are not CNSA 2.0 parameter sets (ML-KEM-1024 and ML-DSA-87 are selectable); nothing here is FIPS 140-3 or NIAP validated | FAQ Ver. 2.2 |
| Cloudflare / Google 2029 | "Cloudflare commits"; Google's the "weaker" commitment | both are targets; neither post ranks itself against the other | Cloudflare blog 2026-04-07; Google blog 2026-03-25 |
| EO 14412 | high-value assets only; "a FAR rule putting contractors on the 2030 date" | high-value assets AND high impact systems (section 4(b)); section 6(c) directs a PROPOSED FAR rule within 180 days, none in the Federal Register as of 2026-10-23 | 91 FR 38483 |
| NIST IR 8547 (report) | "deprecates RSA-2048 and ECC-256 by 2030" | initial public draft; 112-bit strength deprecated after 2030, P-256 only disallowed after 2035. [2026-10-30: superseded. IR 8547 final (October 2026) deprecates all quantum-vulnerable public-key algorithms, P-256 included, after 2030; Round 83.] | NIST IR 8547 ipd, Table 2 |
| FIPS 140-2, M-26-15 | future tense | past: certificates historical since 2026-09-21; agency plans were due about 2026-10-22 | CMVP; M-26-15 |
| QCNN simulability citation | arXiv preprint | PRX Quantum 7, 020304 (2026) | arXiv journal reference |
| E91 decoy-state row (found on the deployed branch) | an E91 run showed "Decoy-state necessity" and its warning that "the decoy states are what make this link work at all" - and the gate written earlier this round ASSERTED four QKD rows for both protocols, so it codified the defect | BB84 only; the E91 test now checks the whole table, not three selected rows | Ma, Fung and Lo, Phys. Rev. A 76, 012307 (2007): an entangled source needs no decoy states |
| Agent prompts (found on the deployed branch) | medical asked why HIPAA needs a "(PQC + QKD)" channel; satellite asked why QSDC beats classical encryption on a link where this page finds QSDC cannot close | neutral questions | HIPAA names no PQC or QKD requirement; the page's own QSDC finding |
| Three missing spaces (found on the deployed branch) | "foundation -demonstrated", "recommendation:BSI", "thequantum_comparison": a JSX line break before an inline tag or a comment drops the space | `{" "}` at each | rendered text |
| References | arXiv:2604.23490 called nothing; arXiv:2604.19256 had its v1 title | 2604.23490 v3 carries the authors' comment that its conclusion contains mistakes (NOT withdrawn; **corrected 2026-12-02: v3 is a withdrawal, 1 KB, marked withdrawn at arXiv**); 2604.19256 has its v2 title | arXiv API |

### Proposals: four adopted in the same PR, two still open

The first four were recorded as proposals and then adopted by the user's decision on 2026-10-24, in
this same PR:

| item | adopted as |
|---|---|
| Eve's error was added linearly to the channel error | composed as independent errors, $`a + b - 2ab`$, at all four sites (`intrinsic_qber` / `e_det_for_bound` and their browser mirrors) through one helper per language. Eve-free figures unchanged; E91 at 50 km with a full attack moves from S 1.29 / e0 0.2722 to S 1.33 / e0 0.2649 (displayed QBER 0.27 either way). The relation $`S = 2\sqrt{2}\,(1 - 2Q)`$ still holds exactly |
| The S > 2 gate never binds | stated in the caption and the code; the device-independent threshold is now computed from the configured f: S > 2.456, Q < 0.0658 at $`f = 1.16`$ (the caption had compared an $`f = 1`$ threshold, S > 2.424, with an $`f = 1.16`$ zero-key point) |
| "Werner state" for Eve > 0 | the caption names the state a mixture of Werner and intercept-resend pairs, separable once $`V'(3 - 2f) \le 1`$ |
| `/orchestration` log lines | "simulated" in the QKD and QSDC log lines, on the graph's quantum nodes and in the diagram legend |

Still open:

| item | why it is a judgement | proposal |
|---|---|---|
| EU AI Act date on the medical line | it said Art. 13 applies from 2 Dec 2027 (Annex III); a diagnostic model is more likely an Annex I product (MDR), 2 Aug 2028 | removed with the market line; UNVERIFIED - needs confirmation which annex applies before restating it anywhere. **RESOLVED Round 69:** Annex I, through the MDR (Rule 11, class IIa or higher), so 2 Aug 2028; the SHAP panel now states each use case's position |
| Honest perfectly-secure QHE expansion | about 15x per Ortega and Martin-Delgado | UNVERIFIED - needs confirmation against the paper before it is quoted. **RESOLVED Round 69, not adopted:** the paper gives no such factor; its only 15 is a coefficient in a T-gate count |

### The concern worth stating above the others

The defect class is the same as every recent round: one copy of several. The novelty sentence had a
third copy, in the technical report, that the plan did not name. The market figures sat in five places,
two of them in the verification records. The E91 protocol test existed and was scoped one branch too
narrowly for the row that needed it - and after the fix, the deployed page showed a fourth BB84-only
row on E91 runs, which a gate I wrote the same day had asserted should be there: a test that selects
the rows it checks cannot see the row it did not select. The new gates enumerate the copies instead of naming one:
`test_public_text_claims_only_what_the_demo_does.py` scans every public text file for market figures,
the three novelty copies and twelve corrected phrases; `test_e91_facts_describe_the_e91_model.py` runs
the real browser module for both protocols and both key-count bands; every check was seeded and fires.

### The readability layer, and what it surfaced (same PR)

The user asked for every page to lead with its key points and fold the rest, with diagrams and 2D/3D
models where prose stood. Doing it surfaced more corrections than it made layout changes:

| page or component | change | what the change exposed |
|---|---|---|
| Overview | an architecture diagram of the stages as they run, each badged real / notional parties / simulated / seeded pad; workstreams and crypto-agility as tables; the Research PoC note moved up unchanged | the pill row drew QRNG as its own stage (it runs inside the PQC handshake), coloured real CKKS as a scaffold and put QKD on the key path; the agility paragraph listed the PQC+QKD combiner and TenSEAL/OpenFHE as demo run options (neither is) |
| Value | the novelty sentence, verbatim, directly under the heading (it was about 1,300 px down; measured at 248-440 px in a $`1280 \times 621`$ window after); a regulatory clock - timeline by jurisdiction plus a table - replacing a 191-word paragraph | every date now carries who it binds and how firm it is; the closing "preparation, not a present-day mandate" sentence stays visible |
| Validations | the real PQC hybrid handshake moved out of a "Quantum simulations" heading; QBER and secure bits against the eavesdropper fraction as a chart | the subtitle dropped "simulated" in demo mode |
| Use-case pages | model curves: BB84 rate with and without decoy states and E91's CHSH value against fibre length (telecom); QSDC secrecy capacity against downlink range (satellite) | without decoy states the bound is zero at EVERY distance shown, so the decoy states carry the whole link; QSDC closes only with the fixed losses near zero (out to about 129 km at 0 + 0 dB), never at a LEO slant range |
| Benchmark, agreement chart, SDN panel, model panel | tables and a stat strip in place of paragraphs; long generated registry prose shows its first sentence with the rest folded at render time (it cannot be edited: CI regenerates it) | four wrong references: "Press Run" for a Start button, "table above", "model panel below", "benchmark below" |
| 3D (three.js, loaded only where drawn) | the QCNN's per-qubit reduced Bloch vectors through the real circuit (a snapshot hook leaves the measured path unchanged); the one-time pad and the downlink geometry as illustrations | the two illustrations are captioned as adding no information: the pad's states lie on one circle, and the channel model has no altitude or elevation |
| Browser benchmark row | security model "computational (RLWE) + garbled-circuit 2PC" | it said "secret-sharing MPC" - the Python row's mechanism - on the row of a browser that runs a garbled-circuit 2PC |
| Satellite tooltips and log | QSDC figures computed at render time by the function the stage runs (`qsdcLink`) | four quoted figures dated from before two formula corrections; at 1 km and 2 + 1 dB the tooltip promised a delivery the current model refuses even with no eavesdropper; the NOT AVAILABLE log quoted the superseded pooled criterion |
| Agent prompts | neutral questions on the medical and satellite pages | they asked the model why HIPAA needs PQC + QKD (it names neither) and why QSDC beats classical encryption on a link the page finds it cannot close over |

Gates added for this part: the Eve composition at all four sites with browser parity, the DI threshold
recomputed independently, no QSDC literal in a tooltip, the decoy row absent on E91, and the existing
accessibility, wide-content and dead-component gates extended to the new components by construction.

### Network-layer key schedules, computed in the tab (same PR)

The user asked for the useful parts of the companion network project (WireGuard, IPsec) to be added
and verified. A browser has no sockets and no kernel tunnel, so what can be added is the key-schedule
MATH, run for real between two in-tab peers, and each piece is held to an official vector where one
exists:

| computation | validated against | computed per spec only |
|---|---|---|
| ML-KEM-768 known-answer test | NIST ACVP-Server (commit 975de31): keyGen 3, encapsulation 3, decapsulation 4 (two valid, two modified ciphertexts) - 10/10 in the browser | - |
| WireGuard handshake (Noise_IKpsk2), PSK from an in-tab ML-KEM-768 + X25519 hybrid through the session key's combiner | the Noise core: cacophony vector (commit 8ee9d41, public domain) - both messages, four transport messages, handshake hash | WireGuard framing (148 / 92 bytes, mac1, TAI64N, indices) per the whitepaper - no authoritative implementation publishes a fixed transcript; two initial-state constants cross-checked against boringtun, labelled non-authoritative |
| IKEv2 key schedule | RFC 7296 prf / prf+ / SKEYSEED / key stream: NIST CAVP SP 800-135 (6 cases); ECP-256 shared secret: RFC 5903 section 8.1 | the RFC 9370 ML-KEM-768 intermediate exchange and the RFC 8784 PPK layer - no official vectors; ML-KEM in IKEv2 is draft-ietf-ipsecme-ikev2-mlkem-09, in the RFC Editor queue (IANA method 36) |

Ten of twelve seeded defects were caught by the check; the two that pass are composition errors in the
RFC 9370 and RFC 8784 layers, which nothing can catch without vectors - stated, not hidden. Sources,
commits and hashes: `references/net-key-schedules.md`; licences: `DATA_LICENSES.md` section 6b. No
performance figure was imported: the companion repository commits none. A positioning diagram shows
the two layers and links the companion demo with its caveat that its QKD is simulated too.

### Walked on the deployed branch (ab105a7)

All ten routes and both not-found paths were walked in a browser on the public demo before the PR:
the architecture diagram, the novelty sentence at 248 px, the regulatory clock (18 rows), the use-case
table, the E91 scenarios on `/orchestration` (0.03 / 2.66 / 0.007286 and e0 0.0297; Eve 1: 0.27 / 1.33 /
0 and e0 0.2649; 0.02 / 2.74 / 0.09037 and e0 0.015), the three key-schedule cards (ACVP 10/10, the
WireGuard checks, CAVP 7/7 and RFC 5903 [corrected 2026-11-18: the 7 counted the six CAVP cases and the RFC 5903 example, which has its own row; the CAVP row now reads 6/6]) with their chunks fetched only on click, the posture table and
3D view on an inference page, the E91 caption under an eavesdropper, and the computed QSDC tooltips
(+0.1150, -64.7390). At a 390 px emulated phone viewport every route measured zero horizontal page
overflow. One defect was found and fixed in this PR: the diagram's QSDC label paired the 24.5 dB
channel loss with a g that includes the detector's 4 dB ($`g = 701`$ is 28.5 dB), while the log printed the
same g at 28.5 dB; both now say which loss they name.


## Round 57: a docstring that beat a baseline it did not, and a gate that tells a withdrawal from a claim

Started before Round 58 and finished after it, on its own branch. Two source files - the distiller's
docstring and the OPS-SAT trainer's comment - carried one identical sentence: the CKKS student's
minority-class F1 and AUC-PR "beat both the teacher (0.9189) and the published baseline (0.979)".
Against `models/metrics.json`:

| quantity | claimed | recorded |
|---|---|---|
| student auc_pr | 0.9810 | 0.968055 - below the published 0.979 |
| student minority-class F1 | 0.9391 | 0.904348 (`student_metric`, metric_name minority_class_f1) |
| teacher | "0.9189" | that is the teacher's F1, read against the student's AUC-PR; the teacher's auc_pr is 0.968107 |
| degree-1 "before" figures | 0.8485 / 0.9235 | recorded in no committed artefact |

Both copies are corrected together, and say what the record does support: at 209 expanded features
(210 parameters with the bias) and one encrypted dot product, the student TRACKS its teacher on the
declared metric - 0.968055 against 0.968107 - which is a fidelity-at-low-cost result, not a win.

**The gate.** `tests/test_prose_does_not_beat_a_baseline_the_record_does_not.py` fails when a source file
says a model beats, passes, exceeds or outperforms a published baseline (named within three lines) that
the record puts it below. A correction must quote what it withdraws, so the corrected text contains the
sentence the gate looks for; the first version told the two apart by counting double quotes back to the
start of the comment block, which misfired on the very correction it protected - Python source is full
of quote characters. It is now an explicit convention: a retracted claim is quoted between
`WITHDRAWN-CLAIM-BEGIN` and `WITHDRAWN-CLAIM-END`, those spans are blanked before the scan, and nothing
else is exempt. The markers must balance and each span must hold a paired quotation, so the exemption
cannot become a loophole. Seeded four ways - an unmarked boast, a dangling BEGIN, a span with its
opening quote removed, and a quoted but unmarked boast - and all four fire.

The commit that started this branch was authored with the wrong identity and is re-authored here, as
this repository's commits now are, with the account's noreply address.

## Round 59: dependency advisories, which of them reach the public demo, and an agent path nobody had timed

`npm audit` on main flagged 9 production packages, and 16 with the development tooling included; it
counts packages, and several share one advisory (react-router-dom is flagged for react-router's,
mpc-framework for zod's). This round updates what can be updated inside the declared ranges, assesses the rest
against what the public demo actually ships, and gates the one assessment that depends on application
code rather than on packaging.

| packages flagged | main (e2508b3) | this branch |
|---|---|---|
| production only (`npm audit --omit=dev`) | 9: 3 moderate, 6 high | 4: 2 moderate, 2 high |
| including development tooling | 16: 5 moderate, 11 high | 6: 3 moderate, 3 high |

**What moved.** `npm audit fix` without `--force`, so no declared range was widened: 51 lockfile
versions changed, 2 packages were added and 7 removed. The ones that matter are
`@huggingface/transformers` 4.2.0 to 4.3.1, which brings its own `onnxruntime-web` (1.26.0-dev to
1.31.0-dev), `onnxruntime-node` (1.24.3 to 1.30.0, and with it `adm-zip` 0.5.17 to 0.6.1) and `sharp`
(0.34.5 to 0.35.5); `protobufjs` 7.6.4 to 7.6.6, which both copies of `onnxruntime-web` use;
`react-router` and `react-router-dom` 6.30.4 to 6.30.6; and, development-only, `postcss`, `browserslist`, `nanoid`, `source-map-js` and
`baseline-browser-mapping`. The `react-router-dom` range now starts at the patched release (`~6.30.6`,
was `^6.27.0`), because 6.30.2 to 6.30.5 carry GHSA-jjmj-jmhj-qwj2 and main resolved to 6.30.4. That
advisory needs an application with an open redirect, which this one does not have (see the gate below),
so the public demo was not exposed through it; the floor is raised anyway so that a fresh resolve cannot
land in that range.

**What remains, and whether the public demo reaches it.**

| package | advisory | fixed in | reaches the public demo? |
|---|---|---|---|
| react-router, react-router-dom (moderate) | GHSA-wrjc-x8rr-h8h6: open redirect through a backslash in a `<Link>` or `useNavigate` target built from attacker input | react-router 7.18.0, a major upgrade | No. Nothing calls `useNavigate`, and every link target is a literal or comes from the static NAV and USECASES lists; the one query parameter the app reads, `?usecase=`, is checked against USECASES and never becomes a link. Held by the gate below. |
| react-router (moderate) | GHSA-337j-9hxr-rhxg: constructor injection through `deserializeErrors()` in SSR hydration | 7.18.0 | No. The advisory says it does not affect Declarative Mode; the app renders one `<BrowserRouter>` and does no server rendering or hydration. |
| zod, through mpc-framework (high) | GHSA-mrhx-c7xc-m3w5: memory exhaustion while validating an oversized array | zod 4.6.6; no mpc-framework release | No. mpc-framework imports zod only in its PlaintextEngine and errorToString helpers, and none of the built chunks carries zod code. mpc-framework is archived upstream (threat model, Round 55 caveat), so no fix will come from there. |
| vite (8 advisories, 2 high) and esbuild (moderate) | dev-server issues: `server.fs` bypasses, a `.map` path traversal in optimized deps, launch-editor command handling (mostly Windows), esbuild serve-mode CORS | vite 6.4.4, a major upgrade | No. The web image builds with Node and serves the static bundle from `caddy:2-alpine`; no Vite or esbuild process runs in production. `npm run preview` binds every interface, but the preview server carries none of the dev-server code paths these advisories name. `npm run dev` binds localhost only, and the stated conditions (network exposure with `--host`, Windows, middleware mode, or a Vim or Emacs editor plus an attacker-created file name starting with a plus or minus sign) are not this project's setup. That makes them a developer-machine risk, not a zero one. |

**The gate.** `tests/test_navigation_targets_are_not_built_from_input.py` holds the router assessment,
because it is a property of the code and code changes: no `useNavigate` or `redirect(` anywhere in
`web/src`; every `to={...}` expression is on a two-entry allowlist, each entry from a static list; the
`?usecase=` parameter stays validated and never feeds a link; and an anti-tautology check fails if the
scan stops seeing the targets it allows. The value of `to={...}` is read with balanced braces, because a
first regex stopped at the `}` of a template literal's `${}` and then swallowed the next prop. Seeded
three ways - a `useNavigate` import, a `<Link to={searchParams.get(...)}>`, and the NAV targets replaced
by a literal - and each fires the check it should; the restored tree passes.

**The upgraded inference library, timed against the one it replaces.** Of everything that moved, the
inference library is the change a visitor would feel. Measured on one machine (an NVIDIA RTX PRO 6000
Blackwell adapter, Chrome 152 on Linux), both builds served from the same local origin so they share
one weights cache, greedy decoding of exactly 32 tokens, run order A-B-A:

| build | WebGPU, fp32 weights | WASM, q8 weights |
|---|---|---|
| 4.2.0 (main) | 41.3 s and 36.3 s; 1136 ms per token | 0.44 s and 0.33 s |
| 4.3.1 (this branch) | 30.1 s and 23.9 s, then 33.2 s and 25.4 s; 748 and 795 ms per token | 0.36 s and 0.28 s; 96 tokens in 0.87 s |

Both versions emit the same tokens. In the app itself, on the branch build, the agent answered on WebGPU
in 74.4 s and 18.2 s on two runs with the weights cached (sampling, so the lengths differ), and on every
run the quantum-safe MCP envelope authenticated and the tampered copy was rejected. The upgrade is not a
regression on either backend.

**A defect the timing exposed, recorded and not fixed here.** On this machine the WebGPU path, which the
agent prefers whenever a GPU adapter exists, is about 80 times slower per token than WASM, and no first
run finished inside the panel's 120 s limit. Locally the 313 MiB of fp32 weights it fetches
(`onnx/model.onnx`) took 277 s on their own, and main's build timed out the same way; on the public
demo the same file arrived in 19.6 s and the first run timed out anyway, because generation itself runs
at 0.75 to 1.1 s per token for up to 96 tokens. Warm runs took 18 to 117 s, depending on the sampled
length. The model's label in
`src/qsh/config/defaults.py` reads "tiny, ~80 MB", a figure that matches the old
`decoder_model_merged_quantized.onnx`, which neither version loads; WASM loads the 226 MiB
`model_quantized.onnx`. The panel's second Transformers.js model is further off: by the Hub's file
listing, `onnx-community/Qwen2.5-0.5B-Instruct` would fetch a 1901 MiB `model.onnx` on WebGPU and a
488 MiB `model_quantized.onnx` on WASM (sizes from the listing, not timed here). Only the WASM path had
been exercised before (the verification log records transformers-wasm at 2430 ms). Both defects are on main and on the public demo today. The fix changes
which backend and weights the panel uses and the text that describes them, so it is left for its own
change. UNVERIFIED - needs confirmation: whether WebGPU is this slow on other GPU and OS combinations.

**Walked on the public demo with this branch deployed** (57f42b2, serving `index-B6Uw15BG.js`, the
file name the local build produced). All ten pages render their headings with no error boundary and
zero horizontal overflow at desktop width. Links clicked inside the app keep the same document, so
client-side routing works on 6.30.6; an unknown path renders the not-found page with only the static
targets; `/orchestration?usecase=nonsense_value` shows its fallback notice and no link carries the
value. The medical pipeline ran all eight stages and signed its summary (ML-DSA-65, verified true). The
agent timed out on its first run and answered on the second, on WebGPU, in 85.0 s; the envelope
authenticated and rejected the tampered copy. Two observations on the same WebGPU path, neither caused
by this change: the published medical ResNet-18's `session.run` alone took 18216 ms on `onnx-webgpu`
(the README records a gap of the same order, 12842 ms against 42 ms on WASM, and attributes it to a
software adapter; this adapter is hardware), and the inference tier's ONNX Runtime (1.27.0, not moved
here) logs at error level that some nodes were not assigned to the WebGPU provider.


## Round 60: the small models run on WASM unless the visitor selects WebGPU

**Round 59 closed first.** PR #55 merged as fdcd939, the demo was redeployed from main and serves the
bundle the branch walk saw (`index-B6Uw15BG.js`), and `npm audit --omit=dev` on merged main reports
the branch's 4 (checklist NS11).

**What changed.** Round 59 found that both in-browser model tiers took WebGPU whenever a hardware
adapter existed, and that on the machine measured that path was the slow one by one to two orders of
magnitude. The fix chosen: WASM by default, WebGPU one selection away, and sizes that match the
download.

- Defaults in the single source of truth: `WebConfig.tfjs_default_device` and
  `WebConfig.onnx_default_backend`, both `wasm`, exported to `config.defaults.json`.
- The agent: a Backend select (WASM by default; WebGPU disabled without a usable adapter).
  `runTransformersJs` decides the device from the request first and the adapter check second, and a
  WebGPU request on a machine without an adapter runs WASM and says so in the result.
- The ONNX tier: `loadModel` takes the requested backend, its session cache is keyed on model and
  requested backend, and `OnnxStatus.requested` records what was asked beside `backend`, what was
  granted. The pipeline sends `onnx_backend` only when WebGPU is chosen (a Model backend select beside
  Published model); the single-row run and the whole-sample verification both use it, and the log says
  when WebGPU was selected but no usable adapter existed.
- Sizes: each Transformers.js model is pinned to a commit and records the dtype and the bytes of the
  weights file per backend, from the Hub's file listing at that commit. The loader passes `dtype` and
  `revision`, so the size the picker computes describes the file that is fetched: distilGPT-2 is 237 MB
  of q8 weights on WASM and 328 MB of fp32 on WebGPU, Qwen2.5-0.5B 512 MB and 1994 MB.
- The agent's 120 s limit now measures a stall, not the total. A first run reports its download
  ("downloading onnx/model_quantized.onnx 49% of 237 MB"), each event resets the limit, and a download
  that is still arriving is no longer reported as a timeout.
- Public text: three README passages, `docs/architecture.md`, the panel note that called WASM "the
  slower" backend, and the timeout note that advised "a WebGPU-capable browser". Both phrases are
  retired in `test_public_text_claims_only_what_the_demo_does.py`.

**Measured locally, on the machine Round 59 measured** (Chrome 152, NVIDIA RTX PRO 6000):

| path | before (Round 59) | now |
|---|---|---|
| agent, first run | timed out at 120 s, on WebGPU | 13.7 s on WASM, of which 10.8 s was the 237 MB download |
| agent, warm | 18 to 117 s, on WebGPU | 1.6 s, on WASM |
| agent, WebGPU selected | - | 99.9 s including the 328 MB download; answered, envelope verified |
| medical ResNet-18, one `session.run` | 18216 ms on onnx-webgpu (public demo) | 37.43 ms on onnx-wasm; 7649.87 ms with WebGPU selected |
| medical pipeline, all stages | 63.6 s (public demo) | 16 s; all three published models re-verified PASS on 156 rows, on both backends |

**The gate.** `tests/test_small_models_default_to_wasm.py`: WASM is the default in both configs;
neither tier derives its backend from the adapter's existence alone; every Transformers.js model is
pinned and records dtype and bytes for both backends, and its label carries no size; the loader passes
`dtype` and `revision`; the picker computes its size from the bytes; and the agent's limit measures a
stall. Seeded nine ways - the default set to webgpu, a typed size in a label, the revision removed, the
device decided by the adapter alone in each tier, `dtype` not passed, the panel showing the typed
label, a total-time limit, and no progress reported - and each fires the check it should.

**What this does not establish.** One machine. UNVERIFIED - needs confirmation: whether WebGPU is this
slow on other GPU, driver and OS combinations; and how much of the ResNet's WebGPU time is ONNX
Runtime's per-node fallback for the int8 operators (the console warns that some nodes were not
assigned to the WebGPU provider). The runtime's profiler would answer the second, and was not run.

**The archived garbled-circuit tier: what could replace it (researched, nothing changed).**
`mpc-framework`, `emp-wasm-engine` and `summon-ts` are archived, and `mpc-framework` pulls the zod that
carries GHSA-mrhx-c7xc-m3w5. Checked at the GitHub API on 2026-10-24:

| candidate | licence | state | protocol |
|---|---|---|---|
| `sine-fdn/polytune` with `sine-fdn/garble-lang` | MIT | not archived; last commit 2026-09-30; latest release v0.2.0-alpha.4 (2025-12-29), a pre-release | WRK17b multi-party authenticated garbling, "secure against malicious adversaries that can control up to all-but-one of the parties" (its README) |
| `tlsnotary/mpz2` (formerly `privacy-scaling-explorations/mpz`) | GitHub detects no licence file | not archived; pushed 2026-10-16; no release | half-gates, semi-honest |

Polytune is the closer fit: the same protocol family as the tier today, maintained, and its browser
example runs every party from one page (through an HTTP broker; an in-memory channel would have to be
written). The cost is a Rust and wasm-pack step in the web build and an alpha API. mpz would mean a
downgrade to semi-honest security and a threat-model change. Nothing was built or run. UNVERIFIED -
needs confirmation: that two Polytune parties complete over an in-memory channel on WASM's single
thread; what the argmax costs in time and bytes; whether the Summon-built circuit can be expressed in
Garble; and the state of the other candidates looked at (swanky, emp-ag2pc, webSPDZ, MPyC-Web, JIFF),
none of which was confirmed here to run both parties in one tab without a server.

**Walked on the public demo with this branch deployed** (67394fa, serving `index-BnD6oAsI.js`, the file
name the local build produced). All ten pages render their headings with no error boundary and zero
horizontal overflow at 1280 px, and the pages carrying the new selects measure zero overflow at 390 px
(both selects end at $`x = 262`$). The Model backend select appears only where a published model exists.
The agent's first run on WASM answered in 11.0 s including the 237 MB download, which before this
change timed out on every first visit, and a warm run took 1.4 s. The medical pipeline ran in 14 s
with ResNet-18 on onnx-wasm in 38.17 ms, the satellite pipeline in 6 s with Telemanom on onnx-wasm in
3.98 ms, and every re-verifiable published model passed on both pages. With WebGPU selected, the
medical pipeline took 45 s, ResNet-18 ran on onnx-webgpu in 7363.55 ms, and verification still passed.
One ONNX Runtime warning, logged at error level, was seen on the satellite page: the Telemanom graph
declares an output of {1,6} and the whole-sample evaluation produces {128,6}. The scores verified, and
whether the warning predates this change was not checked.


## Round 61: react-router 7, which clears the two router advisories Round 59 could only assess

**Round 60 closed first.** PR #56 merged as f08cf8f, the demo was redeployed from main and serves the
branch walk's bundle (`index-BnD6oAsI.js`), and the agent answered there on `transformers-wasm`.

**What changed.** `react-router-dom` ~6.30.6 is replaced by `react-router` ~7.18.4, and the seven
imports now name `react-router`: in v7, `react-router-dom` is only a re-export of it. The 7.x line
was chosen over the newer 8.x because 8 requires React 19.2.7 and Node 22.22, and this project is on
React 18.3; 7.18.4 requires React 18 or later and Node 20 or later. `@remix-run/router` leaves the tree
(v7 carries its own router), and `cookie` 1.1.1 and `set-cookie-parser` 2.7.3 arrive as v7's
dependencies. v7's behavioural changes were checked against the app rather than assumed harmless: the
routes are flat with absolute paths, one `*` catch-all and no nested routes or `Outlet`, so the change
to relative paths inside splat routes does not apply, and nothing uses the data-router APIs v7 removed.

| packages flagged | Round 60 main | this branch |
|---|---|---|
| production only (`npm audit --omit=dev`) | 4 | 2: `mpc-framework` and `zod`, one advisory |
| including development tooling | 6 | 4: adds `vite` and `esbuild`, which Round 62 addresses |

The entry chunk grows by 16 KB raw, 5.7 KB gzipped (1.5%).

**Verified locally on the built bundle** (`index-CSWSJrjw.js`): links clicked inside the app keep the
same document across five routes; the active nav link is right on each, with `end` keeping the root
link from matching every page; Back returns to the previous route; an unknown path renders the
not-found page; `/agentic-ai` redirects to `/usecases`; all five `/usecase/:id` pages render and an
unknown id says there is no such use case; `?usecase=telecom_ids` selects telecom and
`?usecase=nonsense_value` shows its fallback notice; and the finance pipeline ran all nine stages, both
models verified PASS and the summary signed. All six `check:*` scripts pass.

**The navigation gate stays.** `tests/test_navigation_targets_are_not_built_from_input.py` was written
to hold an assessment the upgrade has now made unnecessary. It is kept, with its docstring and
messages rewritten, because the property it holds - no link target built from input - is an open
redirect under any router version, and the next bypass of the library's own checks would make it
reachable again.

**Walked on the public demo with this branch deployed** (7ac17e6, serving `index-CSWSJrjw.js`, the file
name the local build produced). Seven routes reached by clicking kept the same document with the right
active nav link; Back worked; the not-found page, the `/agentic-ai` redirect, every `/usecase/:id`,
an unknown id, the `?usecase=` selection and its fallback all behaved, with zero horizontal overflow;
the medical pipeline verified all three published models and signed its summary; and the console
carried no router warning.


## Round 62: vite 6, which clears the dev-server advisories

**Round 61 closed first.** PR #57 merged as ebb60c0, the demo was redeployed from main and serves the
branch walk's bundle (`index-CSWSJrjw.js`), clicked navigation works there, and the production audit on
main reports 2.

**What changed.** `vite` ^5.4.10 becomes ~6.4.5, which brings `esbuild` 0.25.12 in place of 0.21.5,
and the `@vitejs/plugin-react` range starts at 4.7.0, the release that declares vite 6 support (it was
already the installed version). 6.4.5 rather than 7 or 8: the advisories are fixed from vite 6.4.4 and
esbuild 0.25.0, and 6 is one major hop from 5.

| packages flagged | Round 61 main | this branch |
|---|---|---|
| production only | 2 | 2 (`mpc-framework`, `zod`) |
| including development tooling | 4 | 2: `vite` and `esbuild` cleared |

**What vite 6 could have broken, checked.** The build emits the same 23 assets, including the same four
wasm files and the GIF worker, and the entry chunk grows 4.5 KB gzipped (1.2%). The dev server - the
part of vite the advisories were about - starts, serves the app with the project's COOP and COEP
headers, transforms `main.tsx`, and refuses `/@fs/etc/hosts` with 403. On the built bundle
(`index-BlGVcorX.js`) the medical pipeline completed all eight stages: CKKS ran with node-seal's wasm
fetched through its `?url` asset; the garbled-circuit 2PC ran its non-linear half in 704.84 ms over
209.83 KB; ResNet-18 ran on onnx-wasm in 42.18 ms; all three published models verified PASS; and the
summary was signed. The GIF worker asset the `?url` import names is referenced from the entry and
served as JavaScript, and the agent's dynamically imported Transformers.js chunk loaded and answered on
WASM in 2.4 s. All six `check:*` scripts pass.

**Walked on the public demo with this branch deployed** (29f1db6, serving `index-BlGVcorX.js`, the file
name the local build produced; the image's Node build stage built it with vite 6). All ten pages render
with no error boundary and zero horizontal overflow. The medical pipeline completed: encrypted
inference 1292.4 ms (CKKS 604.81 ms, the garbled-circuit non-linear half 687.59 ms), ResNet-18 on
onnx-wasm in 36.72 ms, the published models verified PASS and the summary signed, with both wasm assets
fetched at 200. The agent answered on WASM in 2.5 s with the envelope authenticated and the tampered
copy rejected, and the console showed no error.


## Round 63: the archived garbled-circuit tier, rebuilt on Polytune and measured, not adopted

**Round 62 closed first.** PR #58 merged as 966b44b, the demo was redeployed from main and serves the
branch walk's bundle (`index-BlGVcorX.js`), and `npm audit` on main, development tooling included,
reports the two packages behind the one zod advisory.

**What was built.** `prototypes/polytune-argmax/` computes what `secureArgmax` in `clientMPC.ts`
computes - the argmax of N additively shared logits, only the index revealed - on `sine-fdn/polytune`
(pinned to commit 47dc378) with the circuit written in Garble, both parties in one tab over an
in-memory channel (Polytune's own channel is compiled out on wasm32). It is a measurement, not a
replacement: nothing under `web/` imports it and the web image does not build it, which
`tests/test_prototypes_stay_out_of_the_web_build.py` holds - no reference from `web/`, no Rust
toolchain in `docker/Dockerfile.web`, and the build outputs gitignored. Seeded three ways (an import
from `web/src`, a `cargo` step in the web Dockerfile, the root rule for `pkg/` removed), and each fires.
The third did not at first: wasm-pack writes a `.gitignore` of `*` into `pkg/`, so `git check-ignore`
kept passing with no root rule at all, and would have stopped the day the directory was regenerated
without it. The check now requires the root rules as well as the effective state.

**The build environment, and why it is a container.** Polytune requires Rust 1.89 and the host's system
Rust is 1.88, so the host route - the `rust-std-static-wasm32-unknown-unknown` package plus
`wasm-pack` - cannot build it, although it works for crates the host compiler can. `build.sh` builds a
builder image from the official `rust:1.99.1-bookworm` (pinned by digest) with the wasm32 target,
`wasm-pack` 0.15.0 and `wasm-bindgen-cli` 0.2.129, and runs the native test and `wasm-pack build`
inside it as the calling user. The README's Dev environment section and the prototype's own README
carry the steps. The image is 2.4 GB; a cold build of the crate took 50 s.

**Measured** (Chrome 152, the development machine; emp-wasm's byte and message counts and its 10-class
times from replicating `secureArgmax` in Node 22 against the installed packages, whose byte count
matches the 209.83 KiB the pipeline reports):

| implementation | classes | correct | protocol time | bytes | messages |
|---|---|---|---|---|---|
| Polytune | 2 | 6 of 6 | 117.5 to 120.1 ms warm, 150.5 ms first | 1,018,898 | 69 |
| emp-wasm (shipped) | 2 | 3 of 3 | 690 to 730 ms in the browser | 214,861 | 43 |
| Polytune | 10 | 3 of 3 | 589 to 603 ms | 7,184,705 | 195 |
| emp-wasm | 10 | 3 of 3 | 745 to 767 ms | 1,241,896 | 55 |

The native test agrees with the plaintext argmax in all four of its cases. Polytune's circuit has 400
AND gates at 2 classes and 2,997 at 10; its wasm package is 458 KB gzipped with the Garble compiler
inside, against 486 KB gzipped for the chunk carrying emp-wasm and mpc-framework.

**What it means.** The open question Round 60 recorded - whether two Polytune parties complete over an
in-memory channel on WASM's single thread - is answered: they do, and correctly. In one tab Polytune is
about six times faster at 2 classes and 1.3 times faster at 10, and it is maintained. Against that it
sends 4.7 to 5.8 times the bytes and 1.6 to 3.5 times the messages, which is the cost that matters once
the parties are separate hosts, and it adds a Rust build step and an alpha API to a tier that has none.
Nothing is replaced in this round.

**The client-side Rust decline still stands.** It concerned tfhe-rs: no FHE evaluation in its WASM build,
and a licence that withholds patent rights. Neither applies to Polytune, which is MIT and evaluates in
the tab - but adopting it would still be its own decision, on the network numbers this round did not
take. UNVERIFIED - needs confirmation: the timings over a real link; a security review of the
integration and of Polytune's alpha API; the effect of `wasm-opt`, which was not run.


## Round 64: the two garbled-circuit engines, measured over a real, shaped network

**Round 63 closed first.** PR #59 merged as 2977f69 and the demo was redeployed from main, serving the
unchanged bundle (`index-BlGVcorX.js`).

**Why this round exists.** Round 63 measured Polytune about six times faster than the shipped emp-wasm
in one tab, but sending about five times the bytes, and recorded that the order might reverse between
separate hosts. The decision recorded for this round was to measure that with real transport before
anything is replaced: delay, bandwidth and loss applied to actual TCP connections, and verified by
measurement rather than taken from the settings.

**How.** `prototypes/net-bench/` runs each party in its own tab, on different sites (127.0.0.1 and
localhost) so the browser gives them separate processes. The tabs exchange messages over WebSockets
through two relay containers, one per direction, each shaped by netem on its own interface (one-way
delay of half the round trip, the bandwidth cap, the loss, netem's default 1000-packet queue). Both
engines use the same transport code. Each configuration is calibrated first, by an echo test and a bulk
transfer of random bytes through the same relays, and the relays record the kernel's TCP_INFO per
connection. Toxiproxy was considered and not used: it terminates TCP on both sides and shapes the byte
stream in user space, so the browsers' TCP would have seen a near-zero-RTT link and congestion control
would never have been exercised. netem shapes the segments themselves; the containers hold `NET_ADMIN`
for their own namespaces only, every port binds to 127.0.0.1, and everything was removed afterwards.

**The first smoke test was wrong, and the counters said so.** It reported 297 Mbit/s through a
10 Mbit/s link. netem's own counters showed 7,720 bytes sent while the relay had forwarded 2 MB: the
websockets library negotiates permessage-deflate by default, and the test's repeated-byte payload had
compressed to nothing. The relay now disables compression, calibration sends random bytes, and the
same test measured 9.03 Mbit/s, a 51.3 ms echo against the configured 50, and the congestion window
growing to 114 segments while smoothed RTT rose from 25 ms to 130 ms as the queue filled.

**Results** (Chrome 152, one machine; median of three runs, completion being the later of the two
parties; all 120 runs returned the right index):

| classes | RTT | Mbit/s | loss | emp-wasm | Polytune | faster |
|---|---|---|---|---|---|---|
| 2 | 1 ms | 10 | 0 to 1% | 935 to 953 ms | 853 to 856 ms | Polytune, 1.09 to 1.11x |
| 2 | 1 ms | 100 | 0 to 1% | 764 to 779 ms | 234 to 246 ms | Polytune, 3.10 to 3.33x |
| 2 | 10 ms | 10 | 0 to 1% | 1153 to 1366 ms | 1019 to 1031 ms | Polytune, 1.13 to 1.32x |
| 2 | 10 ms | 100 | 0 to 1% | 999 to 1001 ms | 404 to 409 ms | Polytune, 2.44 to 2.48x |
| 2 | 50 ms | 10 | 0 to 1% | 2070 to 2129 ms | 1832 to 1874 ms | Polytune, 1.13 to 1.14x |
| 2 | 50 ms | 100 | 0 to 1% | 1952 to 2152 ms | 1205 to 1518 ms | Polytune, 1.42 to 1.63x |
| 10 | 10 ms | 100 | 0 | 1158 ms | 1698 ms | emp-wasm, 1.47x |
| 10 | 50 ms | 10 | 0 | 3038 ms | 8363 ms | emp-wasm, 2.75x |

At 2 classes Polytune finished first on every link, despite its traffic (1,018,898 bytes in 69
messages against 214,861 in 43). At 10 classes the order reverses, because Polytune's traffic grows with
the circuit (7,184,705 bytes in 195 messages against 1,241,896 in 55). Calibration matched the settings
within about 1.7 ms of RTT and at 90 to 95% of the shaped rate, except where real TCP limits it - 1% loss
at 10 ms on 100 Mbit/s (33.8 Mbit/s) and at 50 ms (7.9 on 10, 10.4 on 100) - and slow start on the
50 ms, 100 Mbit/s link (76 Mbit/s for an 8 MB transfer). Loss raised retransmissions (14 to 27 per
three Polytune runs at 1%, 0 to 8 for emp-wasm, which sends fewer segments) without changing the order.

**What it means for the demo.** Every secure argmax the demo runs is the 2-class case: the finance and
medical models have two output rows, and genomics builds a two-row one-vs-rest margin from its PRS. On
that workload Polytune was faster on all 18 links, as it was in one tab. A use case with many classes
under MPC - the telecom student has 8 output rows, but telecom does not run the secure argmax - would
favour emp-wasm.

**On the page.** `/validations` gains a card with two bar charts (2 classes, no loss, 10 and 100 Mbit/s;
Polytune hatched as well as coloured) and the full table, drawn from `web/src/lib/mpcNetBench.json`, a
copy that `prototypes/net-bench/analyze.py --web` derives from `results/summary.json`.
`tests/test_mpc_net_bench_copy_matches_the_record.py` regenerates the copy from the record and requires
equality, and checks that every recorded run was correct; seeded with one edited figure, it fails.
Checked in fixed-width frames, the card renders both charts with their titles and six bars each, at
1280 px and at 390 px, with no horizontal page overflow; the table has its own scroller, because at
some widths its ten columns widened the card.

UNVERIFIED - needs confirmation: other machines, browsers and real wide-area paths; and the cost of the
relay hop, which every message pays twice (sender to relay, relay to receiver) and a direct WebRTC path
would not.

**Walked on the public demo with this branch deployed** (135de10, serving `index-C7imNzTk.js`, the
file name the local build produced). The network card renders on `/validations` at 1280 px and 390 px
with both charts (six bars each), the twenty-row table and the key points, and no horizontal page
overflow; the other nine pages render their headings with no error boundary and no overflow.


## Round 65: Polytune replaces the archived garbled-circuit tier

**Round 64 closed first.** PR #60 merged as 8f6adf6, and the demo was redeployed from main, serving the
bundle the branch walk saw (`index-C7imNzTk.js`).

**What changed.** `web/src/lib/clientMPC.ts` now runs the secure argmax on Polytune: a wasm module
built from the new production crate `wasm/qsh-mpc` (Polytune pinned to commit 47dc378, the circuit in
Garble, both parties in the tab over an in-memory channel). The shares, the quantisation and the
`MPCResult` interface its callers use are unchanged. `mpc-framework`, `emp-wasm-engine` and `summon-ts`
were removed - 20 packages left the tree, zod among them - and `npm audit` reports 0, development
tooling included, from 16 when Round 59 began.

**How it is built.** `docker/Dockerfile.web` gains a Rust stage on `rust:1.99.1-bookworm`, pinned by
digest, with the wasm32 target, `wasm-pack` 0.15.0 and `wasm-bindgen-cli` 0.2.129. It runs `cargo test`
before it builds the module - in every image build, the public demo's included, as decided - and
`CARGO_JOBS` (default 2) limits its parallelism, because the demo host is shared. The layers above the
crate's COPY are cached, so a deploy that does not change the crate does not recompile it.
`scripts/build_wasm.sh` exports the same stage's output for local development, the local CI's step 8,
and GitHub CI's web job, which runs it with four jobs. The generated package (`web/src/wasm/qsh_mpc`)
and notices are gitignored and kept out of the Docker context, as is `prototypes/`.

**Third-party notices.** 69 Rust crates are compiled into the module: the normal-dependency closure for
wasm32, without proc-macros and build dependencies. All are under permissive licences - MIT, Apache-2.0,
BSD-2/3, Zlib, Unicode-3.0, CC0 or the Unlicense. MIT and BSD require their notices to travel with a
distributed binary, so `wasm/qsh-mpc/notices.py` runs in the stage and writes
`/licenses/qsh-mpc.txt`, quoting each crate's OWN licence files with its copyright lines. It fails the
build on a licence outside its permissive list, on a crate with no licence file, or on output that
does not cover the whole closure. The Validations card links it.

**Verified locally on the built bundle** (`index-Cpq7ooVo.js`): the medical pipeline's secret-shared
non-linear stage took 139.17 ms (690 to 730 ms on emp-wasm) and its end-to-end encrypted inference
742.66 ms (about 1300 ms before), exchanging 995.02 KB (1,018,898 bytes); every published model verified
PASS and the summary signed. Finance: 116.59 ms, 995.02 KB. Measured side by side in the same browser,
five runs each, finance's non-linear stage took 697.1 to 907.5 ms on the Round 64 build (emp-wasm,
209.83 KB per run) and 115.8 to 141.0 ms on this one (995.02 KB). emp-wasm's first run was its fastest
and Polytune's its slowest. Genomics reports its MPC figures scaled by
the selected architecture's operation count (x33, labelled so on the page): 3920.9 ms and 32.8 MB,
from a measured unit of 118.82 ms. That scaling is unchanged from before. The module and its loader
were fetched with 200, and `/licenses/qsh-mpc.txt` is served as text/plain with 69 entries. The
Validations card shows the engines as "emp-wasm (replaced)" and "Polytune (now shipped)", with the
notices link, at 390 px with no overflow.

**The gates.** `tests/test_the_mpc_tier_runs_on_polytune.py` holds:
- the archived packages, and zod, absent from the manifest and the lockfile;
- `clientMPC.ts` loading the qsh_mpc module and nothing from the old stack;
- the Rust stage pinned by digest, limited to two jobs by default, and running `cargo test` before
  `wasm-pack build`;
- the build stage copying the module and the notices into place;
- the notices' permissive list free of copyleft, and the generator's refusal checks present;
- the page linking the notices;
- the module and notices never committed.

Seeded six ways - an archived package re-declared, `cargo test` removed from the image, the digest
removed, GPL added to the list, the link removed, and the parallelism raised to eight - and each fires.
`test_prototypes_stay_out_of_the_web_build.py` was narrowed rather than weakened. It forbade any Rust
toolchain in the image, and the image now has one on purpose; it still forbids building anything under
`prototypes/`, and requires the stage's only Rust source to be `wasm/qsh-mpc/`. The E91 test that
bundles `clientCompute.ts` stubs the module path in place of the three removed packages.

**What it costs.** Five times the bytes per argmax (995 KB against 210 KB), which costs nothing in the
tab and was measured not to change the 2-class order on any link in Round 64. A Rust stage in the image:
a first build on a clean host pulls the official image and compiles the tools, and later builds reuse
the cached layers. And a pre-release dependency, pinned to a commit. A model with many classes under
MPC would be slower than it was under emp-wasm.

**Walked on the public demo with this branch deployed** (2a7183a, serving `index-Cpq7ooVo.js`, the file
name the local build produced). This was the demo host's first build of the Rust stage. The whole
deploy, from the fetch to the restart, took about 11.5 minutes. The deploy script prints each step's
result, not its output, so the `cargo test` lines were not captured. The step still ran and passed:
it is a `RUN` in the image's Rust stage, a failing test exits non-zero, and the script reported the
image built. All ten pages render their headings with no error boundary and zero horizontal overflow,
at 1280 and at 390 px, with no `NaN`, `undefined` or `[object Object]` on any of them.
- Medical: the secret-shared non-linear stage took 139.96 ms over 995.02 KB. With CKKS (591.05 ms),
  the encrypted tier took 731.01 ms. ResNet-18 ran on onnx-wasm in 31.33 ms, all three published
  models verified PASS, and the summary signed.
- Finance: 118.64 ms over 995.02 KB, PASS, signed.
- Genomics: 4638.48 ms over 32.8 MB, labelled as the x33 architecture scale of a measured 140.56 ms
  unit. It completed and signed. It has no published browser-tier model to verify, which is unchanged.

The module and its loader were fetched with 200 on each run. `/licenses/qsh-mpc.txt` is served as
text/plain with 69 entries, Polytune's MIT text among them. On `/validations` at 390 px the card shows
"emp-wasm (replaced)" and "Polytune (now shipped, hatched)" in both charts and links the notices in a
new tab, and nothing in it overflows. The console showed no error.


## Round 66: secret-sharing masks from the CSPRNG, and the argmax shared modulo $`2^{32}`$

**Round 65 closed first.** PR #61 merged as 421eb7a, and the demo was redeployed from main. It serves
the bundle the branch walk saw (`index-Cpq7ooVo.js`): nothing under `web/` changed after that walk, so
the same hash was expected. All ten pages were walked again at 1280 and 390 px. The medical pipeline
took 143.21 ms over 995.02 KB, all three published models verified PASS, and the summary signed.

**What was wrong.** Both of the demo's secret-sharing masks came from the run's seeded generator:
mulberry32, 32 bits of state, keyed on the seed the page shows.
- The secure argmax in `clientMPC.ts`: `a_k = floor(u() * 2^16)` and `b_k = q_k - a_k + 2^16`. Anyone
  with the seed could recompute every mask. A mask bounded to $`2^{16}`$ also hides a value only
  statistically: `b_k` for two logits up to 1024 apart differ in distribution by up to
  $`1024 / 2^{16} = 1/64`$.
- The secure sum in `clientCompute.ts`: `mask = floor(u() * p)`. It could be recomputed in the same
  way, and it was biased, because scaling a 32-bit output to `[0, p)` is uniform only when p divides
  $`2^{32}`$, which no odd prime does.

Nothing on a page claimed perfect hiding for either, and in one tab both parties are notional. The
source comment did claim more than held: "neither party's circuit input reveals a logit". It is the
same defect as the Round 40 finding about the QOTP mask, in a line that never contained the word
"mask", which is how it stayed out of that sweep.

**What changed.**
- `web/src/lib/csprng.ts` (new) draws from `crypto.getRandomValues`. `randomWords(n)` gives uniform
  32-bit words. `randomBelow(p)` gives a uniform value below p by rejection, with no modulo bias.
- The argmax shares each quantised logit modulo $`2^{32}`$: `a_k` is a uniform 32-bit word and
  `b_k = q_k - a_k mod 2^32`, so each share alone is uniform whatever the logit. `secureArgmax` no
  longer takes a generator.
- Garble panics on integer overflow rather than wrapping (`push_panic_if(overflow, Overflow)` in its
  compiler), so the circuit adds in 64 bits, where two 32-bit values cannot overflow, and casts back to
  32. Its compiler keeps the low bits on a narrowing cast, which is the reduction mod $`2^{32}`$. Dropping the
  offset also shrank the circuit. At 2 classes it went from 400 AND gates and 1,018,898 bytes to 367
  and 944,619 bytes. At 10 classes it went from 2,997 and 7,184,705 to 2,852 and 6,857,722. The message
  counts (69 and 195) are unchanged. The crate's `#[ignore]` test `report_circuit_size` prints these.
- The secure sum draws each mask with `randomBelow(p)` and still advances the run's generator once per
  secret, as it did when it drew the masks. So a seed selects the same inputs downstream as before,
  including the row `private_inference` encrypts. The argmax's draws were the run's last, so removing
  them moves nothing.

**Not changed, and why.** The QOTP demo key in `quantumSim.ts` stays on the seeded generator, as
Round 40 decided: that key decides the circuit's output, so a CSPRNG key would make the page's class
irreproducible, and the disclosure beside it says anyone with the seed can recompute it. The cost
model's shares in `mpcNonlinear` run no protocol and say so ("representative, not cryptographic"). The
Python side was checked: `qsmpc/shamir.py` draws its coefficients with `secrets.randbelow`. The masks
in `secure_summation.py` are a simulator's measurement outcomes, not classical shares.
`docs/threat-model.md`'s key table now lists all three browser sites with their sources.

**Verified locally on the built bundle** (client-only, as the demo builds it):
- **Seeded figures unchanged.** Genomics, which runs the secure sum before `private_inference`, was run
  on the Round 65 build and on this one. They agree on every seeded figure: secure sum 235 over Z_239
  from 7 parties, PRS -0.2332, class 0, and the same top SHAP driver. The encrypted-batch agreement
  differs between them (0.87 and 0.93), and it differed as much across runs of this build alone
  (0.93, 0.90, 0.83). CKKS draws its own encryption noise, and 7 of the 30 rows are ties that the
  noise decides.
- **Medical.** The published ResNet-18 ran on held-out row 116 and predicted "normal", and the
  encrypted convolution returned class 1, both as in the Round 65 walk. Its MPC exchanged 922.48 KB
  (944,619 bytes), all three published models verified PASS, and the summary signed.
- **Finance.** 120.07 to 142.37 ms over three runs, against 115.8 to 141.0 ms on the Round 65 build:
  the smaller circuit does not show in the time.
- **Pages.** All ten pages have zero overflow at 390 px. The Validations card states the new circuit
  beside the measured one.

**The gate.** `tests/test_secret_sharing_masks_come_from_the_csprng.py` checks the change two ways.
- Through the real modules bundled by esbuild:
  - the argmax's shares reach the module as Uint32Array and reconstruct mod $`2^{32}`$;
  - they are fresh on every call and span the 32-bit range;
  - a generator passed anyway does not reach them;
  - `randomBelow` stays in range, is uniform for $`p = 3`$, and refuses moduli outside `[1, 2^32]`.
- Statically:
  - the secure sum uses `randomBelow` and keeps the stream;
  - the circuit adds in 64 bits with no offset, and its test wraps;
  - across `web/src`, no statement draws share or mask material from a seeded generator, except the two
    waivers, each tied to its disclosure.

It was seeded eight ways, and each seed fires:
- Math.random masks bounded to $`2^{16}`$;
- the secure sum back on `u()`;
- the stream advance removed;
- the circuit offset restored;
- the QOTP disclosure removed;
- the rejection removed from `randomBelow`;
- a new seeded "pad" in another module;
- a generator parameter re-added to `secureArgmax`.

The crate's own test now uses masks across the whole 32-bit range, including `u32::MAX`, so most of its
pairs wrap.

UNVERIFIED - needs confirmation: that Garble's narrowing cast keeps the low bits is read from its
compiler source and confirmed by the wrapping test cases, not by Garble's documentation, which does
not state it.

**Walked on the public demo with this branch deployed** (3e35a26, serving `index-8fBHAG75.js`, the file
name the local client-only build produced). The deploy took about 4 minutes: the crate changed, so the
Rust stage recompiled it and ran its `cargo test`, while the tool layers above it came from the cache.
All ten pages render with zero horizontal overflow at 1280 and at 390 px. No page shows `NaN`,
`undefined` or `[object Object]`, and the console showed no error.
- Medical: 137.33 ms over 922.48 KB, and the encrypted tier took 726.22 ms. The published ResNet-18
  ran on row 116 and predicted "normal", and the encrypted convolution returned class 1, all as before.
  All three published models verified PASS, and the summary signed.
- Genomics: the same seeded figures as the Round 65 build. The secure sum was 235 over Z_239 from 7
  parties, the PRS -0.2332, the class 0, and the top driver unchanged. The scaled MPC traffic was
  30441.82 KB, which is 33 times the 944,619-byte unit. It signed.
- Finance: 135.98 and 114.28 ms over 922.48 KB, PASS, signed.

The module (`qsh_mpc_bg-BLEWuLKJ.wasm`) and its loader were fetched with 200, and the notices are still
69 entries. The Validations card shows the new circuit beside the measured one.


## Round 67: every locked dependency checked against the advisories, daily

**Round 66 closed first.** PR #62 merged as 5d34ca8, and the demo was redeployed from main. It serves
the bundle the branch walk saw (`index-8fBHAG75.js`). All ten pages were walked again at 1280 and
390 px. The medical pipeline took 137.7 ms over 922.48 KB, all three published models verified PASS,
and the summary signed.

**Why this round exists.** Rounds 59 to 65 brought npm audit from 16 flagged packages to 0,
development tooling included, by hand: each round ran it and recorded the count. Nothing kept the
count at 0. An advisory published against a package that is already locked changes nothing in the
repository, so no push-triggered check can see it. And the 69 Rust crates compiled into the MPC wasm
since Round 65 had never been audited at all.

**What was added.**
- `scripts/audit_deps.sh` runs both checks, or one of them (`npm`, `rust`).
  - npm: `npm audit --audit-level=info` in `web/`, with development tooling included.
  - Rust: cargo-deny 0.20.2, `check advisories sources`. It runs in the same digest-pinned
    `rust:1.99.1-bookworm` image as the web image's wasm stage, as the calling user, with cargo-deny
    and its advisory database cached in `wasm/qsh-mpc/.cargo-home/`. Nothing is installed on the host.
- `wasm/qsh-mpc/deny.toml` sets the policy. Every RustSec advisory fails the check, whether it is a
  vulnerability, unsound, unmaintained or yanked, unless it is ignored with a reason. Only crates.io
  and the pinned Polytune repository may supply crates. Licences are left to `notices.py`, which
  already refuses them at build time, so the rules are not kept in two formats.
- `.github/workflows/audit.yml` runs the script, so the local and GitHub checks cannot drift apart:
  - daily at 03:17 UTC, on demand, and on any push to main or pull request that touches a manifest, a
    lockfile, the policy, the script or the workflow;
  - with read-only permissions, and no third-party action;
  - with the Rust job caching cargo-deny between runs.
- `.dockerignore` keeps `deny.toml` out of the image's context, so editing the policy does not
  invalidate the cached Rust stage.

**What the first audit found.** npm: none. Rust: one advisory, and no vulnerability.
- RUSTSEC-2025-0141 says bincode 2.0.1 is unmaintained. Its team stopped development after a
  harassment incident, and the advisory lists no safe upgrade.
- Polytune 0.2.0-alpha.4 pulls it in. Polytune's main branch is still at the commit pinned here
  (47dc378), and it still depends on bincode.
- The policy ignores this advisory, with its reason. It reopens when Polytune moves off bincode. A
  vulnerability in bincode would be a separate advisory with its own ID, and it would fail the check.
- With unmaintained advisories allowed, cargo-deny reports nothing: no vulnerable, unsound or yanked
  crate.

**Verified locally.**
- `bash scripts/audit_deps.sh` passes. npm reports "found 0 vulnerabilities", and cargo-deny reports
  "advisories ok, sources ok" with exit 0.
- The first Rust run took 70 s, pulling the image and compiling cargo-deny. A cached run takes 1 s.
- The failure paths were each made to fire:
  - with the ignore removed: exit 1, on bincode;
  - with no git source allowed: exit 8, "git source not explicitly allowed";
  - with the npm check pointed at a scratch project that locks minimist 1.2.0: exit 1, one critical
    advisory.

**The gate.** `tests/test_dependency_advisories_are_checked_on_a_schedule.py` holds:
- the workflow's daily schedule, its on-demand trigger, and the paths it watches on push and on pull
  requests;
- its read-only permissions, and both jobs running the script, with no audit action;
- the script auditing development tooling at the lowest level, with cargo-deny pinned, in the wasm
  stage's own image;
- the policy's rules for every class of advisory and every source;
- each ignored advisory carrying a reason, and also being listed in the test with the condition that
  reopens it;
- the policy staying out of the image.

It was seeded nine ways, and each seed fires:
- a weekly schedule;
- a lockfile not watched on pull requests;
- `--omit=dev`;
- a different Rust image;
- an unreviewed ignore;
- a second git source;
- a third-party action in place of the script;
- the policy back in the image context;
- unmaintained advisories counted only for direct dependencies.

`B905` in the Round 66 test (a `zip` without `strict=`) was fixed on the way.

UNVERIFIED - needs confirmation: the first scheduled run. GitHub starts scheduled workflows only from
the default branch, so it can be observed only after this merges.

**On GitHub, on this pull request.** The workflow ran because the pull request touches the files it
watches.
- The npm job printed "found 0 vulnerabilities" in 7 s.
- The cargo-deny job printed "advisories ok, sources ok" in 3 minutes, most of it compiling cargo-deny
  on a cold cache.
- The two CI runs on the same head passed.

**Walked on the public demo with this branch deployed** (db7d58f). It serves `index-8fBHAG75.js`, the
same bundle as Round 66, as expected: nothing the image builds changed, and the policy file is outside
its context. All ten pages render with zero horizontal overflow at 1280 and at 390 px. The medical
pipeline took 135.73 ms over 922.48 KB, all three published models verified PASS, and the summary
signed.


## Round 68: the Polytune integration reviewed

**Round 67 closed first.** PR #63 merged as 8e496a9, and the demo was redeployed from main. It serves
the same bundle (`index-8fBHAG75.js`). All ten pages were walked again at 1280 and 390 px. The medical
pipeline took 133.85 ms over 922.48 KB, all three published models verified PASS, and the summary
signed. The audit workflow's first run on main came from the merge's push:
- npm printed "found 0 vulnerabilities";
- cargo-deny printed "advisories ok, sources ok", in 3 minutes on a cold cache, because main cannot
  read a pull request's cache;
- the run saved a 68 MB cache on main for the scheduled runs.

UNVERIFIED - needs confirmation: the first scheduled run has not happened yet.

**Why this round exists.** Round 65 adopted a pre-release library for the tier the demo describes as
malicious-secure, and nobody had reviewed how the demo uses it.

**Polytune, at the pinned commit (47dc378).**
- Preprocessing: `mpc()`, the only public entry, always runs it among the parties by OT extension.
  The trusted-dealer mode is crate-private, so the demo cannot reach it.
- Randomness: `rand`'s thread-local CSPRNG, seeded from the OS. On wasm32 that means
  `crypto.getRandomValues`, through getrandom's `wasm_js` backend. Shared randomness comes from a
  commit-then-reveal coin toss (`shared_rng`). The fixed seeds in its source are in tests.
- Statistical security: the parameter is 40.
- Upstream: no security advisory is published. Two security issues are open, and
  `docs/threat-model.md` records what each means here.
  - #63: the KOS15 consistency check rests on a lemma that was later proved false. The corrected
    check is not yet ported to Polytune.
  - #100: an AES-CTR PRG never repeats a block, which a birthday-bound test could notice.
  Neither changes the demo, whose parties share one tab. Both qualify the claim for two hosts, as does
  the pre-release status. README and `clientMPC.ts` now say so where they state the protocol's
  security.

**The integration: three findings, all fixed.**
- **A failure was reported as the wrong one, with a cost model under measured keys.** Any failure of
  the hybrid returned `null`, the caller printed "node-seal did not load", and it published the cost
  model's split as `fhe_linear_ms`, `mpc_nonlinear_ms` and `mpc_comm_kb`, the keys the measured path
  fills.
  - It is the defect the comment beside it describes, which an earlier round fixed for one key, the
    only one the gate listed.
  - An MPC failure can be the protocol aborting on a failed MAC or commitment check, which is what
    malicious security looks like from the honest side. That read as a missing library.
  - Now `realClientHybrid` returns which half failed and why. The fallback puts that cause in
    `encrypted_tier` and in its log line, and publishes the split only as `_representative` keys.
- **Nothing checked the circuit's answer.** Both parties' shares are in this tab, so `clientMPC.ts`
  now computes the same argmax in the clear, with the circuit's tie rule. Each run reports
  `mpc_matches_clear` and says loudly if the two disagree.
- **No bound on the input.** The index comes back as a u8. The crate now refuses more than 255
  values before compiling, instead of failing inside generated Garble source. A crate test covers it.

**Verified locally on the client-only build.**
- Normal runs: the index checked in the clear on all three pages. Medical gave index 1. Finance gave
  0, in 142.01 ms over 922.48 KB. Genomics gave 0, with secure sum 235, PRS -0.2332 and class 0, as
  before.
- With the MPC module's wasm removed from a copy of the build:
  - `encrypted_tier` read "failed: the garbled-circuit MPC did not run to completion
    (WebAssembly.instantiate(): expected magic word 00 61 73 6d, found 3c 21 64 6f @+0)". The missing
    file was answered with the page's own HTML by the SPA fallback.
  - The measured keys were absent, and the representative ones read 4320 ms, 576 ms and 90 KB.
  - The summary still signed, and no page showed `NaN` or `undefined`.
- With node-seal's wasm removed instead, it read "failed: the in-browser CKKS computation failed
  (Aborted(CompileError: ...))".

**The gates.**
- New: `tests/test_the_polytune_integration_reports_what_happened.py`.
  - Behaviourally, through `clientMPC.ts` with a stub module: the clear index is independent of the
    module and breaks ties like the circuit, and a thrown protocol error reaches the caller.
  - Statically: the failure report, the cause in the fallback, the self-test and the crate's bound.
  - It also pins the reviewed Polytune commit, so moving it fails until this review is redone.
  - It was seeded nine ways, and each seed fires.
- Widened: `test_a_config_constant_never_wears_a_measurements_name.py` now lists the three split keys
  and treats the cost model's row as a configuration read. Run against the Round 67 code, it fires on
  exactly the three lines that were wrong.

UNVERIFIED - needs confirmation:
- whether any independent audit of Polytune exists;
- how much #63 matters in a two-host deployment, which needs the attack's precondition checked against
  Polytune's OT use, not only the maintainers' view.

**Walked on the public demo with this branch deployed** (96c515c, serving `index-BV0XWvvL.js`, the file
name the local client-only build produced). Each pipeline reported `mpc_matches_clear` 1 and logged
the index checked in the clear:
- Medical: index 1, 136.08 ms over 922.48 KB. The three published models verified PASS, and the
  summary signed.
- Finance: index 0, 139.52 ms, PASS, signed.
- Genomics: index 0. The secure sum was 235, the PRS -0.2332 and the class 0, all unchanged, over
  30441.82 KB. It signed.
- The module and its loader were fetched with 200.

All ten pages render with zero horizontal overflow at 1280 and at 390 px, and the console showed no
error. The failure paths were not exercised on the public demo, because that would mean breaking the
deployed build. They were exercised locally, above.


## Round 69: the open items researched, and the AI Act stated per use case

**Round 68 closed first.** PR #64 merged as d0cc4b7, and the demo was redeployed from main. It serves
the bundle the branch walk saw (`index-BV0XWvvL.js`). The medical pipeline checked its index in the
clear (`mpc_matches_clear` 1), took 132.06 ms over 922.48 KB, verified PASS and signed. All ten pages
were walked again at 1280 and 390 px.

**Why this round exists.** Three items had stayed UNVERIFIED across rounds:
- which part of the EU AI Act a medical model falls under;
- the "about 15x" expansion attributed to Ortega and Martin-Delgado;
- whether official vectors now exist for the RFC 9370 and RFC 8784 layers.
Each was read at its primary source in October 2026.

**The AI Act.**
- Regulation (EU) 2026/1744, the Digital Omnibus on AI, sets the high-risk requirements (Chapter III
  Sections 1 to 3, Art. 13 among them) to apply from 2 December 2027 for Annex III systems and from
  2 August 2028 for Annex I systems. It was published in the Official Journal on 24 July 2026 and
  entered into force on 27 July 2026. The regulatory clock already carried both dates correctly.
- Per use case, on the Act's own terms:
  - **Medical** would be high-risk through Art. 6(1) and Annex I. Diagnostic software is a medical
    device of class IIa or higher (MDR, Annex VIII Rule 11), so a notified body assesses it, and its
    date is 2 August 2028.
  - **Genomics** would be the same through the IVDR. Polygenic risk software is an in-vitro diagnostic
    of class C (Rule 3, human genetic testing).
  - **Finance** is not high-risk. Annex III 5(b) covers the creditworthiness and credit scoring of
    natural persons, fraud detection excepted, and anti-money-laundering monitoring evaluates
    transactions, not creditworthiness.
  - **Telecom** is not high-risk. Recital 55 says a component used solely for cybersecurity is not a
    safety component, so Annex III 2 does not reach an intrusion detector.
  - **Satellite** is not a listed category. It would be high-risk only as a safety component of
    critical digital infrastructure, which depends on deployment.
- What was wrong: the SHAP panel printed "for EU AI Act Art. 13, applicable 2 Dec 2027" on all five
  pages, and it was right for none of them. Four more copies of the same idea were found:
  - two in README, which dated Art. 13 to the Annex III date only;
  - two in Python docstrings (`ai/explainability.py`, `orchestration/stages.py`), which listed
    "credit/AML" as high-risk.
- What changed: `web/src/lib/aiActScope.ts` states each use case's position with its grounds, taking
  both dates from the regulatory clock. The panel prints that sentence, and the README and the
  docstrings now say the same.

**The QHE factor.** Ortega, Fernandez and Martin-Delgado, "Implementing Semiclassical Szegedy Walks in
Classical-Quantum Circuits for Homomorphic Encryption", J. Phys. Complexity 6, 025010 (2025)
(arXiv:2412.01966), gives no expansion factor of about 15. The only 15 in it is a coefficient in a
T-gate count, $`L_{\tilde V} = 15n^2 - 43n + 14 + (2n-3)L_R`$. The paper also restates the no-go result
that perfect security in quantum fully homomorphic encryption costs exponential storage overhead (Yu,
Perez-Delgado and Fitzsimons, Phys. Rev. A 90, 050303 (2014)). The proposal is closed, not adopted,
and no public text quoted the figure.

**The RFC vectors.** Still none, so the page's label "computed per spec - no official vectors" stands.
- RFC 9370's appendix A gives message flows and formulas, with no byte values.
- RFC 8784's one appendix is a rationale.
- draft-ietf-ipsecme-ikev2-mlkem-09 (5 July 2026), which profiles RFC 9370 for ML-KEM, is in the RFC
  Editor's queue and has no vectors either.

**Verified locally.** All four AI Act gates pass, and the new gate was seeded five ways, each seed
firing:
- the blanket date back in the panel;
- medical on the Annex III date;
- AML called high-risk;
- the clock moved;
- the panel not told its use case.
Its scan of tracked text fires on the two pre-fix docstrings. The README's old lines named Annex III
beside the date, so the scan's rule does not flag them, and they were improved anyway.

UNVERIFIED - needs confirmation: the classifications above are a reading of the Act for a
demonstration, not legal advice. In particular, whether a satellite telemetry detector would be a
safety component depends on a deployment the demo does not have.

**Walked on the public demo with this branch deployed** (eda3594, serving `index-ChP1tts5.js`, the file
name the local client-only build produced).
- On each of the five use-case pages, after a run, the line under the SHAP bars states that use case's
  position: medical and genomics through Annex I from 2 August 2028, finance and telecom not
  high-risk, and satellite depending on deployment.
- The medical pipeline still checked its index in the clear.
- All ten pages render with zero horizontal overflow at 1280 and at 390 px.

**Two console messages, both older than this round**, were traced and recorded as proposals rather than
fixed here:
- A 404 for `eval_sample.json` at the pinned revision of `Daemons-Q/qsh-satellite-telemanom-ckks-student`.
  The page already says so: "no published evaluation sample for satellite_comms.student, so its
  recorded metric is NOT reproduced in this tab". The proposal is to publish the sample at a new
  pinned revision, so that this student is checked like the others.
- An onnxruntime warning on the satellite page: "Expected shape from model of {1,6} does not match
  actual shape of {128,6}". The Telemanom export declares a batch of 1, and the page re-scores 128
  rows at once. The result is unaffected, since verification passes at the recorded MAE. The proposal
  is to re-export with a dynamic batch axis.

**Revised before merge, by the user's decision.** The first version stated one deployment per use case.
Where the answer turns on who uses the model, or why, the sentences now say so:
- Finance is not high-risk when a bank monitors transactions. It would be high-risk under Annex III
  6(e) when a law-enforcement authority uses it to profile people while detecting offences, with
  Art. 13 from 2 December 2027.
- Telecom is not high-risk as a cybersecurity tool, "on the reading recital 55 gives", because a
  recital is a reading, not an article. Used exclusively for defence or national security, it is
  outside the Act altogether (Art. 2(3)), which matters on a page titled "Telecom / Defense".
- Satellite gained the same Art. 2(3) sentence.
- Every sentence on the page now ends with "A reading of the Act for this demonstration, not legal
  advice."
Both added provisions were read at their sources: Art. 2(3) excludes systems used "exclusively for
military, defence or national security purposes", and Annex III 6(e) covers profiling by or on behalf
of law-enforcement authorities in detecting, investigating or prosecuting offences. The gate now
holds both conditions, the attribution to the recital and the caveat, and it was seeded four more
ways, each seed firing. Redeployed (6b76af4, `index-CXjkbFrg.js`) and walked: after a run, all five
use-case pages print the revised sentence with its caveat. The medical index is still checked in the
clear, and all ten pages render with zero overflow at 1280 and 390 px.


## Round 70: the areas verified longest ago, re-checked first

**Round 69 is still open, by decision.** PR #65 waits for its wording to be revised further, and the
demo serves its branch. This round is stacked on that branch, so the demo never loses Round 69's
corrections while this one is checked. Its pull request targets that branch until #65 merges.

**Why this order.** The standing request asks for every area to be re-checked against 2026-08+
sources and on the public demo. Every area has a section in the checklist, but most were last
verified between Rounds 47 and 58. This round walks them in that order, oldest first:
- OptiQKD (Round 47);
- the 2D overlays and the corpus licences (Round 56);
- QCNN, PQC, QRNG, SDN and the benchmark (Round 58);
- Agentic AI and MCP (Round 61).

**What held, read at the source or run on the demo** (2026-10-25):
- **OptiQKD.** arXiv:2603.04192 is still at v2 (AML-QKD, 2026-06-01, +14-25 percent), and the repo
  quotes it correctly. On the demo, two runs with the optimiser on return bit-identical results
  (`OQ1`): surrogate SKR $`1.98 \times 10^{-3}`$ to $`3.53 \times 10^{-3}`$, +78.4 percent, 50 evaluations, converged in 22, within
  the `OQ3` ceiling of $`2 + 8 \times 6`$.
- **Licences.** All eight corpora were re-read at their sources of record and are unchanged.
  `DATA_LICENSES.md` now carries the list and the date.
- **The 2D overlays.** They render on all five use-case pages: finance 8,192 points, genomics 307,
  medical 569, satellite 529, telecom 3,200, each caption saying whether it is the training corpus.
  After a run, the private-inference scatter draws its 30 rows against the plaintext reference
  (`RD6`).
- **QCNN.** The trained path takes no seed (`qcnnInferTrained(features, w)`), so `QC2` holds by
  construction, and two runs at the same seed return the same class and $`\langle Z_0\rangle`$
  ($`-0.5460`$). The page reports the held-out accuracy 0.8837 beside the logistic regression's 0.9535
  on the same split. No newer peer-reviewed QCNN result on WDBC was found.
- **PQC.** The NIST PQC page (last modified 2026-08-05) shows no FIPS 206 initial public draft and no
  HQC draft. The roadmap holds.
- **QRNG.** The health-test cutoffs on the page match SP 800-90B's formulas at $`H = 0.97`$: the
  repetition count is $`C = 1 + \lceil 20/0.97 \rceil = 22`$, and the adaptive proportion is 601.
- **SDN.** ETSI GS QKD 014/015/020 are unchanged. The panel claims the control plane's standard role,
  not path optimisation.
- **Benchmark.** `PF1`, `PF3`, `PF4` and `PF5` hold on finance. The per-rotation cost is the timed
  rotations over their count: 11.69 ms over 3 rotations gives 3.897 ms, and 9.27 ms over 3 gives
  3.09 ms. The keygen time shows on the first run in the tab and is absent on the second. node-seal
  7.0.0 is still the latest release.
- **Agentic AI and MCP.** The agent answers on WASM with the Art. 50(1) disclosure shown, the envelope
  authenticated under ML-DSA-65, and the tampered copy rejected. MCP's specification is now revision
  2026-07-28, which changes nothing the client mirror uses, and the server code accepts both SDK
  spellings.

**What did not hold, and was corrected:**
- **OptiQKD's description.** The Overview said OptiQKD is a "scikit-learn surrogate + gradient-free
  search", but in the browser it is coordinate ascent over the analytic decoy-state model; scikit-learn
  is the full deployment's surrogate. The page now says which runs where, and the public-text gate
  retires the old phrase. It fires on the old Overview.
- **OptiQKD's gain.** The +78.4 percent is over this demo's defaults, symmetric bases among them
  ($`p = 0.5`$ gives a sifting efficiency of $`0.5`$; $`p = 0.82`$ alone raises it to about $`0.705`$). The
  papers' gains are over tuned static operation. Both run logs (fibre and free-space) and the Overview
  now say the two are not comparable.
- **SP 800-90B.** The August fact-check said "no revision in progress". NIST's own slides (Kelsey, ECW
  2024) describe the next edition: stochastic models required, and no "safe harbor" for the two
  approved health tests. The fact-check now carries the correction, and its consequence for a physical
  QRNG.
- **Checklist QC18 (local only).** It still quoted the pre-Round-46 circuit (median 0.9070, logistic
  regression 0.9651), and drew from them a finding that no longer holds: 0.9535 is below the paper's
  0.96155. It is updated, and no tracked text repeated it.

**Added to the literature, at primary source:**
- Al-Mohammed and Al-Ali's 2026-08 survey (arXiv:2608.08280), for ML-adaptive QKD gains;
- Laschet et al. (arXiv:2608.17539, 2026-08-18), for SDN key relay;
- the MCP revision and SDK version;
- the standards re-check.

UNVERIFIED - needs confirmation: `QC2` with the input held fixed across seeds was not observed on the
page, because the run log does not name the QCNN's input row. It holds by the function's signature, not
by a live observation.

**Walked on the public demo with this branch deployed** (eb1a11c, serving `index-C5xLCvSR.js`).
- The Overview's WS1 card names which surrogate runs where, and it cites both gains as not comparable
  with a run here.
- With the optimiser on, the telecom run logs +78.4 percent and the satellite run +73.9 percent over
  the defaults. Each log line now ends with the comparability sentence.
- Round 69's per-use-case AI Act sentence is still on the finance page, so the stacking held.
- All ten pages render with zero overflow at 1280 and 390 px.
- The console carried only the two satellite messages that Round 69 recorded as proposals, once per
  satellite run.


## Round 71: the evaluation samples drawn from their held-out windows, and the satellite forecaster retrained

**Stacked on Round 70**, which is stacked on Round 69, still open by decision. The demo serves this
branch while it is checked.

**What prompted it.** Round 70 recorded two console messages on every satellite run as proposals: a
404 for the satellite CKKS student's `eval_sample.json`, and an onnxruntime shape warning from
Telemanom. Following them led to the evaluation samples themselves, and then to the satellite model.

**The two console messages.**
- **The 404.** `satellite_comms.student` publishes no evaluation sample by design, since Round 21: its
  metric, event-wise F0.5, is defined over contiguous runs of a timeline and cannot be re-scored from
  independent rows. The browser asked the Hub for one anyway. The registry now carries the reason as
  `eval_sample_reason`, the browser does not request the file, and the log says why it is absent.
  Its model panel said it would be "re-scored on its published held-out sample" when you pressed
  Start. It now says why it is not.
- **The shape warning.** The Telemanom graph declared input `[batch, 250, 6]` and output `[1, 6]`.
  `torch>=2.9` exports through torch.export, which fixes any dimension whose example size is 0 or 1, and
  the exporter traced on one row. The ResNets went through the same call and kept `[batch, 2]`, which
  is why one row had looked safe. The exporter now traces on at least two rows and refuses a graph
  whose output batch is still fixed. Re-exported from the same weights, the new graphs give
  bit-identical outputs on the 256 export fixtures.

**The samples were not all held out, though the log said they were.** It printed "re-scored all N
published held-out rows" for every model. Three samples were drawn from the whole corpus, so about 70
percent of their rows were training rows: the finance teacher's 8,192 rows, the CKKS student's (which
reuses them), and Telemanom's 128 windows. Both generators had also kept their own copy of the
trainer's preprocessing, and both copies had drifted:
- **Finance.** The generator called `graph_features(df)` with neither `fit_on` nor the causal
  aggregates. That computes the 11 per-account features over the whole timeline, the leaky form that
  `causal_account_features` documents and the model was not trained on.
- **Telemanom.** The generator back-filled, fitted its z-score on the whole series, and said
  "Resampled to 60s" while resampling at 300s.

Both samples now come from the test window, through the trainers' own functions (`load_sorted`,
`temporal_windows`, `preprocess`, `windows`). Each refuses to write unless it reproduces the trainer.
For finance: the 512 export fixtures are byte-identical, and AUPRC through the published graph over
all 1,523,504 test rows is 0.123338 against the recorded 0.123341. For Telemanom: the published
z-score constants match, and its first 256 test windows equal the fixtures.

| sample | before | after |
|---|---|---|
| finance teacher, rare-class F1 | 0.5439 at argmax, whole corpus | 0.2032 at its threshold, test window |
| finance CKKS student, rare-class F1 | 0.3761, whole corpus | 0.3132, test window |
| Telemanom, next-step MAE (persistence) | 0.0741 (0.0965), whole timeline | 0.0240 (0.0794), test window |

**Each model now says which split its sample is.** `eval_split` in the registry states it for every
published model, the generator writes it into each sample it builds, and both run-log lines and all
three captions print it. The four samples not rebuilt this round were already drawn from test splits:
OPS-SAT's two from the benchmark's own test partition, telecom's two from the held-out quarter of the
seed-42 split. Their files carry no `split` key, and the page prints the registry's declaration for
them.

**The finance teacher is now scored at its operating point.** The trainer chose a decision threshold
of 0.3869 on the validation window and published it in `feature_spec.json`. The browser scored the
teacher at argmax anyway. The sample now states the threshold, and both the whole-sample check and
the one-row run classify at it. The student needs none, because its cut lives in its intercept.

**On the same rows the student scores above its teacher, 0.3132 against 0.2032.** Over the whole
window the order is reversed: 0.0614 against 0.1519. Enrichment to 2 percent laundering rewards
whichever model flags more, and here the student flags 200 rows to the teacher's 23. Both notes now
say that the order on this sample is not a ranking.

**The student's note had outlived its numbers.** It said the two F1 figures "differ by about 19x"
beside figures 6.1x apart, and gave "roughly 8.7x on the full corpus" for a ratio that is now 20.2x.
Every figure in both finance notes is now computed. The ratio to the all-positive baseline does not
survive the change of prevalence either (8.0x here against 20.2x), and the note says so.

**The medical samples on the Hub still said a flat "CC BY 4.0".** On 2026-08-10 the registry and
`DATA_LICENSES.md` downgraded that claim to "asserted by MedMNIST; the upstream BUSI grant is NOT
verifiable". One of the generator's two hardcoded copies of the sentence was corrected, but no
sample was rebuilt, so all three BreastMNIST samples kept the old wording, and the medical page's
log printed it. The provenance now comes from the registry's attribution and licence. Rows and
expected figures are unchanged.

**The published satellite forecaster had kept a leak the trainer no longer had.** The weights on the
Hub were trained on 2026-08-09 with the z-score fitted on the whole series, test window included: its
`feature_spec.json` matched the whole-series mean and standard deviation to six decimals. Round 34
fixed the trainer three days later, and the model was never retrained. **Retrained in this round, by
decision:**
- Next-step MAE over all 441,600 test windows is 0.0250, against 0.0764 for persistence: about 3.1x
  better.
- The detector still flags 2 points of 441,600, and neither falls inside one of the 3 scored events.
  Event-wise F0.5 is therefore 0 (tp=0 fp=2 fn=3), where the two leaky runs had recorded 0.714286 and
  0.454545.
- Point-adjusted F1 falls from 0.9937 to 0 with it. One flagged point inside a long event had carried
  all of it.
- The CKKS student was re-distilled in the same run: agreement 0.9756, and both models score 0.
- The isolation-forest baseline reproduces exactly (0.000248).

Three events cannot rank detectors, so this is one more draw from the distribution the existing notes
describe, now measured without the leak.

In the same change:
- The trainer's default cadence is now 300s; it was 60s, while the model and its record said 300s.
- Its two notes compute their counts from the run they describe. They had said "THREE labelled
  anomaly events" and "flags 2 points out of 441,600" as literals.

**A stale artefact on the Hub.** ResNet-50's repo still served an int8 graph uploaded on 2026-08-09,
quantised from weights that a later retrain replaced. That retrain's int8 missed the agreement gate
(0.9865 against 0.99) and was withheld. The export report beside it said fp32 only was served.
`upload_folder` never deletes, so the file had stayed at the head through six publishes. It is
removed in this round's commit, by decision; earlier revisions keep it. `publish_hf.py` now refuses
to publish while the head holds files the local folder does not produce, and `--delete-stale`
removes exactly those files in the same commit.

**Also found and fixed:**
- **The finance 2D overlay was built from the old sample.** `web/public/data/finance/real_2d.json`
  takes its points from the finance evaluation sample, so it plotted the whole-corpus rows and
  called them "the exact held-out rows the browser scores". It is rebuilt from the new sample. The
  chosen pair still reads best among the readable ones, at 0.1269 where it read 0.2302; the
  unreadable winner reads 0.1400, where it read 0.3195.
- **Two overlay figures did not reproduce under the estimator their gate states.**
  - Satellite's literal, 0.8492, was its pair-selection figure, fitted on the train split; the
    stated estimator gives 0.8057.
  - The gate's band of 0.08 had admitted it. On the new finance rows the same band also admitted the
    single-feature reading (0.0621 against 0.1269), which the band exists to exclude.
  - Both figures are now computed in the generator with that estimator, and the band is 0.01.
- **`record_metrics` lost the retired-pin marker.** When a model was recorded twice without a publish
  in between (a re-export, then the retrain it led to), the second write dropped
  `hf_revision_invalidated_by_retrain`. The page would then say "never pinned" for a model that had
  been published. It now keeps the marker, with a test.
- **README.** It said "All ten repos are public" against eleven published, and "the evaluation sample
  for each" when one publishes none by design. Its own next paragraph warns that this sentence is
  the copy that rots. It is corrected and now gated.
- **`DATA_LICENSES.md`.** It dated MedMNIST v2 to *Nature Scientific Data* 2022; the paper is
  *Scientific Data* 10:41 (2023).

**Published and re-pinned** (seven repos, all public, every file at the pin byte-identical to the
local artefact):

| model | revision |
|---|---|
| `finance_aml.gbm` | `18e1155696cc` |
| `finance_aml.student` | `f3b06875c573` |
| `medical_fl.resnet18` | `7e8857738637` |
| `medical_fl.resnet50` | `7642daf58202` |
| `medical_fl.student` | `88b71bb37aa4` |
| `satellite_comms.telemanom` | `93be9a22bab8` |
| `satellite_comms.student` | `b18afd4ee268` |

**Gates.** Three new files and two widened, seeded 15 ways, and each seed fires:
- `tests/test_an_exported_graph_keeps_its_batch_axis.py`: a Telemanom-shaped LSTM exported from one
  row keeps a symbolic output batch and matches torch at batch 5; the detector names a fixed batch and
  stays quiet otherwise; and every local graph is consistent.
- `tests/test_an_evaluation_sample_says_which_split_it_is.py`:
  - every published model declares its split or why it has none;
  - the page prints the split;
  - `preprocess` fits its z-score on the training window and back-fills nothing, and
    `temporal_windows` cuts the test window off the end (both on synthetic data, so CI runs them);
  - both generators draw from the trainers' test output;
  - each rebuilt sample states the registry's split, and the teacher's states its threshold;
  - the finance notes quote the figures beside them;
  - the README's repo count matches the registry.
- `tests/test_publishing_leaves_no_stale_artefact.py`: through `publish()` with a fake Hub client, a
  stale file stops the publish, `--delete-stale` removes exactly that file, and a dry run reports it.
- `tests/test_model_pins.py`: two retrains in a row keep the retired pin.
- `tests/test_the_separability_figure_reproduces.py`: the band narrowed from 0.08 to 0.01; it fires
  on the old finance literal.

UNVERIFIED - needs confirmation: whether earlier event-wise figures would have reproduced without the
leak cannot be known now. Only one leak-free run exists, and with three events a second run could
differ by a whole event.

**Walked on the public demo with this branch deployed** (8920c56, serving `index-Dafzn7-a.js`):
- **Finance.**
  - Both models PASS on the rebuilt sample with `|delta| 0`. The teacher's line says it was classified
    at its decision threshold, 0.3869.
  - The verification card, the precision-recall caption and the overlay caption name the split; the
    overlay reads AUC-PR 0.1269.
  - The teacher's note says the order of the two models on this sample is not a ranking.
  - The garbled-circuit argmax matched the clear one, and the run summary was signed.
- **Satellite.**
  - Telemanom PASSes on its test-window sample (MAE 0.02, `|delta| 4.86e-17`).
  - The student's log line and its model panel both say it publishes no sample by design.
  - The page made six Hub requests, none to the student's repository. The console shows no 404 and
    no onnxruntime shape warning.
- **Medical.** All three models PASS with `|delta| 0`, and the provenance carries the downgraded
  licence wording.
- **Telecom.** Both models PASS. Each line names the registry's split for the two samples this round
  did not rebuild.
- **All ten pages, at 1280 and 390 px.** No overflow, and no NaN, undefined or `[object Object]`. The
  console carried only the browser's own "Failed to create WebGPU Context Provider" warnings, from a
  machine without a usable adapter.

UNVERIFIED - needs confirmation: the first scheduled run of the dependency-advisories workflow (Round
67) was due at 03:17 UTC on 2026-10-26 and had not appeared by 07:30 UTC. The workflow is active on
main and its trigger block is valid. GitHub documents that scheduled runs can be delayed or dropped
under load, so this is recorded as not yet observed rather than as broken.


## Round 72: the items carried as UNVERIFIED, read at their sources

**Stacked on Round 71**, which is stacked on Rounds 70 and 69; all three are held by decision. The
demo serves this branch while it is checked.

**What was carried, and what each turned out to be.**
- **An independent audit of Polytune (Round 68).**
  - None is published. Two pull requests (#34, merged 2025-01-07, and #36) apply feedback "from our
    security audit", but the auditor, the scope and the findings are not disclosed.
  - There is no SECURITY.md and no advisory, and GitHub's private vulnerability reporting is off.
  - #340 (2025-12-22) removed a fixed seed from the OT-extension sender's generator, which a
    since-yanked pre-release had shipped. The pinned commit postdates it: its only fixed seeds are in
    test code.
- **How much upstream #63 matters on two hosts (Round 68).**
  - It is a gap in the proof at Polytune's parameter of 128, not a practical break: the one attack
    better than negligible needs a field size divisible by 20.
  - Each party runs the OT extension in both directions, so on two hosts either one can play the
    attacking receiver.
  - What is at stake is the other party's global key ($`\Delta`$): its MAC key, and for the garbler its
    free-XOR offset.
- **A further question, found while reading #63's code.**
  - The check's challenge is drawn from the pairwise stream agreed at the start of preprocessing,
    before the receiver sends its matrix. KOS15 samples it after, and so did Polytune until commit
    1f56564 (2024-11-06), whose own title says it reduced communication rounds.
  - None of the published analyses covers the earlier ordering. Its consequences are not assessed
    here.
  - A comment asking the maintainers was drafted for #63, for the user to post, by decision.
  - README and `clientMPC.ts` no longer say the layer "already runs a malicious-secure protocol"
    without saying that the implementation's claim is open between hosts. The demo, with both parties
    in one tab, is unaffected.
- **Garble's narrowing cast (Round 66).** The documentation still does not say what it does. The
  compiler keeps the low bits with no panic, both in `garble_lang` 0.7.0-alpha.1, the version this
  build compiles, and at the latest commit. Its tests require the result to equal Rust's `as`.
  Closed at the source.
- **wasm-opt (Round 63).** Measured on the demo's crate.
  - Binaryen 120 makes the module 20 percent smaller raw but only 4 percent gzipped (458,400 to
    439,154 bytes).
  - The argmax was right in 20 of 20 random cases, exchanged the same 944,619 bytes, and kept the same
    median time.
  - Binaryen 108, the version the build image's Debian release ships, produces a module that fails at
    load.
  - It stays off, and `wasm/qsh-mpc/Cargo.toml` records why.
- **`QC2` with the input held fixed (Round 70).** The page cannot show it: the pipeline draws its
  input row with the run's seeded generator, so a new seed is a new row. The property belongs to the
  function, which takes no seed. A new gate runs the browser's module on all six shipped QCNN
  artifacts twice, with different generators installed, and requires identical outputs. It fires when
  hidden randomness is injected.
- **Whether a satellite detector is high-risk (Round 69).** Read again at EUR-Lex.
  - "Depends on how it is deployed" was right but hid why. Annex III 2 names critical digital
    infrastructure, which recital 55 ties to point 8 of the CER Directive's annex, and space is a
    separate sector there, as it is in NIS2.
  - So a telemetry detector qualifies only if the satellite service is itself digital
    infrastructure, and only as a safety component. Regulation (EU) 2026/1744 added Art. 6(1a), under
    which a system used solely for performance or other non-safety purposes is not one.
  - Art. 2(3) excludes military as well as defence and national-security use; the satellite and
    telecom sentences had left military out.
  - Both sentences and README's row are corrected, by decision, and the gate checks the new grounds.
    Each new assertion was seeded and fires.
- **BreastMNIST's upstream licence (carried since 2026-08-10).** Read at every source the BUSI
  authors publish.
  - The article's CC BY covers the article. The host page asks only for a citation, in every capture
    from 2021 to 2026. The authors made no repository deposit.
  - The article's supplements, fetched through Europe PMC's API, hold the Baheya Hospital ethics
    committee's approval to publish the dataset publicly and the waiver of consent, and no licence.
  - Every Kaggle mirror carries a licence its uploader chose, none of them an author.
  - So the authors publish no licence, and MedMNIST's CC BY 4.0 is the only one anyone states. The
    three repositories stay public on that basis, by decision.
  - The registry, `DATA_LICENSES.md` and README now say so, and the three medical repos were
    republished so that the Hub states it too: `medical_fl.resnet18` `a04fe6cdbc2b`,
    `medical_fl.resnet50` `8026dd29ca08`, `medical_fl.student` `0f1e96a0f326`. All are public, and
    every file is byte-identical to the local artefact.

**Not resolvable in this round:**
- timings over a real link and a wide-area path, which need a second host;
- WebGPU on other GPU and OS combinations, which needs other hardware;
- the first scheduled dependency audit, due again at 03:17 UTC on 2026-10-27.

**Walked on the public demo with this branch deployed** (3083079, serving `index-PaBzXwGQ.js`):
- **Medical.** The published-model line reads "the BUSI authors publish no licence", and the weights
  come from the new pin (`a04fe6cdbc2b`). All three models PASS, and the garbled-circuit argmax
  matched the clear one.
- **Satellite.** The sentence under the SHAP bars gives the new grounds: critical digital
  infrastructure, space as a separate sector, safety component, and military, defence or national
  security. All three verified models PASS.
- **Telecom.** The sentence names military, defence and national security under Art. 2(3). Both
  models PASS.
- **All ten pages, at 1280 and 390 px.** No overflow, and no NaN, undefined or `[object Object]`.
  The console showed no error.


## Round 73: mathematics in the house form, special symbols out of the documents, and a duplicate entry

**Stacked on Round 72**, all held by decision. This round changes documentation, not the demo; the
browser configuration regenerates unchanged.

**Why this order.** It continues the oldest-first audit: MathJax and the documentation duplicate
scan were last measured in Round 55.

**The house form had drifted, in my own recent text first.**
- Round 55 set display mathematics in `$$...$$` and inline in `` $`...`$ ``. Inside the backticks
  Markdown leaves the content alone, while in a plain `$...$` it may first read `\{`, `\\` or a pair
  of underscores as its own syntax.
- Nothing enforced the form. The Round 70 and 72 sections of this register used plain inline math,
  and so did README, `docs/architecture.md` and `references/REFERENCES.md`.
- One site carried exactly the hazard: `L_{\tilde V} = 15n^2 - 43n + 14 + (2n-3)L_R`, two underscores
  inside a plain span.
- 22 plain sites are converted.

**Mathematics typed as prose, found with the outcome-shaped scan that Round 55 introduced, run again.**
- 30 pieces are converted, among them `modulo 2^32` (three places), `O(lambda^2)`, `R/eta ~ 0.11`,
  `2^-138` and the column names of a paper's table.
- Left as they are, deliberately:
  - quotations, which keep their source's wording;
  - version specifiers such as `>=2.0`, and a date filter;
  - "alpha API", "machine-epsilon" and "F-beta", which are names, not mathematics;
  - the model cards and the Space card, because Hugging Face does not render GitHub's backtick form
    and would show it literally.

**Special symbols, which the user asked the documents to avoid.**
- Every tracked Markdown file is ASCII except two allowed cases, each recorded with its reason:
  - the Space card's `emoji:` field, which Hugging Face shows as the Space icon;
  - one quotation of the page's own text.
- The em dash in the ESA dataset note reached both satellite model cards through the registry. The
  note now uses a hyphen and the cards are regenerated locally. The Hub copies keep the dash until
  those repos are next published.

**The duplicate scan, re-run across the public documents** (README, `docs/` without the register,
log and checklist, `references/`, `DATA_LICENSES.md`).
- Five exact repeated lines over 60 characters. Four are a command repeated in two guides, an
  ASCII-art border, and two tables sharing a header row.
- The fifth was real: **the 2026-08 ML-for-QKD survey (arXiv:2608.08280) was entered twice in
  `REFERENCES.md`.** The second entry was mine, added in Round 70 without finding the first, which had
  cited the paper on 2026-08-12 for a different point. The Round 70 figures now live in the original
  entry, and the Round 70 block points to it.
- Five near-duplicate sentence pairs at a similarity of 0.86 or more, none consolidated:
  - two are a bibliography entry beside the investigation it summarises;
  - two quote the same source in two documents, each in its own context;
  - one is README restating the threat model, which is README's job.

**Proposed, not done:** README is 1,129 lines, and its "Concerns & recommendations" section is 451 of
them, much of it the history of corrections the register already carries. Moving that history here,
and leaving README the current position with a pointer, would shorten the main public document. It
restructures the file most readers see first, so it is left for the user's decision.

**Gate.** `tests/test_markdown_math_uses_the_house_style.py`, seeded three ways, each fires:
- no plain inline math in any Markdown GitHub renders, skipping code blocks and code spans of any
  length;
- no GitHub-only math in the Markdown Hugging Face renders;
- no non-ASCII character outside the two allowed cases, and the allow-list fails when an allowed case
  disappears.


## Round 74: accessibility re-measured, a readout in place of the tooltip, and the calibration chart corrected

**Stacked on Round 73**, all held by decision. This round changes the demo: two chart colours, a
separator, one legend, the heading levels of four kinds of page, a fixed readout under every chart
in place of the floating tooltip, and a calibration chart that is now drawn only where the sample
supports one and only from probabilities.

**Why this order.** The oldest-first audit, continued. The accessibility rows were last measured on
2026-08-15. Two were open by declaration: 1.4.11 non-text contrast, never measured, and the skipped
heading levels. 1.4.13 was carried as open with a stated reason.

**1.4.11 Non-text Contrast, measured for the first time.**
- Every chart mark's colour was resolved the way the browser resolves it (a CSS variable, a constant,
  a helper function, a hatch pattern's base fill) and measured against the card it is drawn on,
  `--panel` (#151c2c).
- Two failures:
  - the score histogram's negative class, #4a5568, at 2.26:1; now #717d92 at 4.09:1;
  - the latency chart's legend swatch, drawn in black at 1.23:1, because the bars are coloured per
    cell and the series has no colour of its own. The legend keyed only that one series and explained
    none of the colours, so it was removed. The ratio chart beside it never had one.
- **My first fix made a third.** The lighter negative class met the positive segment it is stacked on
  at 1.10:1 (1.65:1 before). Stacked segments meet each other as well as the card, and no grey reaches
  3:1 against the card, the hatch base and the hatch lines at once. A card-coloured stroke now
  separates the two segments, as WCAG's own pie-chart example does with a border.
- Against the grid colour every mark passes except the #c05621 threshold line, at 2.88:1. Recorded,
  not changed: the two thin lines meet only where they cross, the Understanding document does not ask
  for marks against gridlines, and lightening the colour would weaken the hatch texture it is also the
  base of (2.82:1 to 2.56:1), which is the second channel for 1.4.1.

**1.3.1 heading levels, closed with no visual change.**
- The app titled every card with h3, in the pages and in the components they render, so
  `/orchestration`, `/usecases`, every `/usecase/<id>` and the not-found page went from h1 to h3. The
  not-found page was not on the checklist's list.
- Hidden h2 section headings now group the cards: four on each use-case page (the simulator, models
  and verification, the benchmark, agentic AI and the control plane) and two on `/orchestration`.
  They use `.sr-only`, which keeps them in the accessibility tree.
- On `/usecases` and the not-found page the cards are the page's sections, so their titles became h2,
  styled as the h3 they replaced.

**1.4.13 Content on Hover or Focus: the checklist was wrong in one place and silent in another.**
- It recorded "zero Escape handlers", counted in this repository. recharts 2.15.4 has one: its tooltip
  box listens for Escape on the document and hides (recharts PR #2925). Measured on the deploy with a
  real key press.
- What it missed: recharts' keyboard layer opens the tooltip on focus and on the arrow keys, and has
  no blur handler, so tabbing out of a chart left its tooltip open over the plot. Measured on the
  deploy with real key presses.
- Hoverable was not met: the tooltip ignores the pointer and follows it at a 10 px offset, so it never
  disappears and can never itself be hovered. **By the user's decision every chart now writes into a
  fixed line under it instead** (`web/src/components/ChartReadout.tsx`). A line in the page flow is not
  hover content: it covers nothing, keeps the last point read, and as a polite live region announces
  each point a keyboard user arrows to. Recharts still finds a `<Tooltip>` in every chart, because its
  keyboard layer needs one; its content renders through a portal into the line, so the floating box
  stays empty. Seventeen charts, converted by one brace-aware transform and checked by a gate.
- The active highlight is cleared once a chart has neither hover nor focus, so Tab no longer leaves a
  chart pointing at a category.
- Measured on a local build with real key presses and a real pointer, before the deploy: arrowing the
  precision-recall curve reads "recall 0.415: precision 0.5620"; hovering an agreement-scatter point
  reads its plaintext and encrypted scores and keeps them after the pointer leaves; after Tab no
  highlight is visible and no floating box has content.

**Found while measuring the walk: a caption that read "0.644against".** The calibration caption wrapped
its prose after a value, and JSX deletes a line break where it meets an expression. The source looked
right, and tsc and the build were green. A parse of every component with the TypeScript compiler found
one more instance (the sidebar brand, glued only in `textContent`). Both are fixed, and
`web/scripts/check_jsx_text_spaces.mjs` now runs in CI and in `scripts/ci_local.sh`. It accepts a
space kept inside the next node and `{" "}`, and it also catches a comment on its own line between
two lines of prose, which glues the words on either side. Seeded three ways, each fires.

**And behind that caption, two real defects in the calibration chart.**
- **The medical pages plotted logits as probabilities.** The chart binned column 1 of the raw output
  as P(positive). That holds for the scikit-learn exports, whose output is named `probabilities`. All
  three medical models are PyTorch exports, whose output is named `logits`, ranging up to 114 on their
  own samples (measured with onnxruntime at the pinned revisions). The deployed medical page said
  "Widest deviation 5.701 at predicted -5.471". The verification verdict was unaffected, because it is
  an argmax. Every published graph names its score output one of the two, so the browser now reads the
  meaning from the name (`web/src/lib/calibration.ts`), applies a softmax to logits, refuses any other
  name rather than guessing, and the binning throws on a value outside [0, 1]. The decision threshold
  is read in two places, the whole-sample evaluation and the one-row run, and both now use the same
  conversion. Measured offline, the three medical accuracies reproduce their recorded figures exactly.
- **No chart should have been drawn there at all.** Checklist row `PP8`, `src/qsh/models/calibration.py`
  and `references/REFERENCES.md` (2026-08-12) all say no page may draw a reliability diagram below
  about 200 events. A Round 51 chart drew one on every binary page anyway, and nothing enforced the
  rule. Counted on the samples the chart is drawn from: finance 164 events, medical 42, satellite 113,
  telecom QML 8 wrong predictions. Only telecom NIDD (250 wrong, 16,129 right) clears it. **By the
  user's decision the floor is now applied strictly**: below 200 events or 200 non-events the page
  draws no curve and states the counts and the reason. The CORP figures in the Models panel remain.
- **PP8 cited the wrong paper.** The 200-events-and-200-non-events rule for a flexible calibration
  curve is Van Calster et al., J Clin Epidemiol 74 (2016) 167-176, verified in the authors' accepted
  manuscript; Riley et al. (Stat Med 2021), which the project cited, argues such rules can be too few.
  The citation is corrected in the checklist, `REFERENCES.md`, the Python calibration module, the
  finance investigation, and the finance model's recorded note, in its generator and its records
  together. That note also said the browser's 164-event sample was "the 2D overlay payload"; it is the
  evaluation sample the chart was drawn from.
- `web/scripts/check_calibration.mjs` asserts the conversion, the refusal, the floor at the published
  counts, and that both readers of a graph use them. Seeded three ways, each fires. It runs in CI and
  as a new step 15 of `scripts/ci_local.sh`.

**A console 404 in the walk, a wrong first explanation, and the defect it led to.**
- The live tab showed "Failed to load resource: 404" after a run, and no page request had failed. I
  blamed the GIF worker, which the build copies verbatim with `//# sourceMappingURL=gif.worker.js.map`
  while the map is not copied, and committed a fix on that basis (d10b0bf).
- **The explanation was wrong.** The server answered that map path with index.html and a 200, so no
  map request could have produced a 404. A fresh tab, through every page and all five runs, logged
  no error at all: the 404 was an entry left in a long-used tab's history, which is exactly what
  checklist row `RS16` warns about. Its source was not identified.
- The dangling reference was real, and harmless. The hook that drops it and the build check stay.
- **What the probe exposed is the real defect.** The container's Caddy answered every missing path,
  including `/assets/`, with index.html and a 200, via `try_files {path} /index.html`. A page loaded
  before a deploy that asks for a chunk hash that no longer exists, or a missing data file, got HTML
  instead of a 404, so the browser reported a MIME or JSON parse error that hides what is missing.
  Both Caddyfiles now fall back to the app shell only for an extensionless route. Measured on a local
  container of the same image: routes, including unknown ones, still get the app; existing files keep
  their types; a missing chunk, data file, `favicon.ico` and `robots.txt` return 404; the page stays
  cross-origin isolated and a full run passes. `tests/test_a_missing_file_is_a_404.py` holds both
  Caddyfiles to it.

**Gates.**
- `tests/test_page_headings_do_not_skip_a_level.py` expands each page through the components it
  renders, resolved through its imports, and fails on any skip. Seeded four ways, each fires.
- `tests/test_chart_accessibility.py` gains: every mark resolves to a colour; every mark reaches 3:1
  against the card; stacked segments reach 3:1 against each other or are separated; a legend keys
  only series with a colour of their own; every tooltip writes into a readout; every readout tooltip
  has a readout; the highlight rule; and the recharts release the readout was measured on. Each is
  seeded and fires.
- `web/scripts/check_jsx_text_spaces.mjs`, `web/scripts/check_calibration.mjs`,
  `web/scripts/check_no_dangling_source_maps.mjs` and `tests/test_a_missing_file_is_a_404.py`, above.

**Carried item closed: the scheduled dependency audit ran.** Its first scheduled run (Round 67, cron
03:17 UTC) appeared at 09:01 UTC on 2026-10-26, 5 h 44 min late, a delay GitHub documents for scheduled
runs under load. Both jobs passed against main at d0cc4b7: cargo-deny (advisories and sources) and npm
audit. This answers the UNVERIFIED notes in the Round 68 and Round 72 sections; checklist row `NS23`
now has the green scheduled run it asks for, observed.

**Walked on the deploy (3c55f7a, `index-BTFyF-rl.js`), in a fresh tab, after the four deploys of this
round.**
- Cross-origin isolated. No heading skip on any of the twelve page variants, before and after runs.
- Five runs. PASS on finance, medical, telecom and satellite; genomics has no published classifier.
- Calibration. Withheld with its counts on finance (164 and 8,028), medical (114 and 42) and telecom
  QML (8 wrong, 592 right). Drawn for telecom NIDD: "Widest deviation 0.030 at predicted 0.502 against
  observed 0.532 (528 rows)", the same two bins an offline onnxruntime run of the pinned graph gives.
- Readouts. Real arrow keys on the BB84 chart wrote "Eve intercept fraction 0.2: QBER (sampled)
  0.0634" and the key bits into the line; Tab cleared the highlight and kept the line; a real pointer
  on an agreement-scatter point wrote its plaintext and encrypted scores and kept them when it left.
  No floating box had content on any page.
- No word ran into a value on any page after the runs.
- Through the shared proxy: a missing chunk, data file, `favicon.ico` and `robots.txt` return 404;
  app routes and an unknown route return the app.
- Console: no errors; four "Failed to create WebGPU Context Provider" warnings, expected in a browser
  without WebGPU. No horizontal overflow at the pane's 309 px or at 1280 px.


## Round 75: the parameters read against their sources, and the MPC tier made real

**Stacked on Round 74**, all held by decision. This round changes what the demo computes: the fibre
key rate and the QBER shown beside it, every satellite channel figure, the QRNG health-test cutoffs,
and, on the server tier, the MPC that the hybrid's non-linear half runs on.

**Why this order.** By the user's choice after Round 74: each parameter, read at the source it cites.
Three of the choices inside the round were the user's too: fix both fibre defects now, adopt a
sourced Micius set, and make the MPC tier multi-party now, and then mask its conversions now.

**PQC.**
- **FIPS 203's input type checks were missing on the Python path.** Section 7.2 step 1 and section
  7.3 step 1 require an encapsulation key of exactly 384k + 32 bytes and a ciphertext of exactly
  $`32(d_u k + d_v)`$ bytes, before the modulus check. liboqs-python copies an input into a buffer of the
  expected size, so a short one is zero-padded and used: measured on liboqs-python 0.16 / liboqs
  0.14, a 1183-byte key was encapsulated to and a 1087-byte ciphertext decapsulated. Both are now
  refused before the call, and tests try each length one short and one long. `check:pqc` had covered
  only the browser library, which rejects both.
- C2SP's ML-KEM modulus vectors now also run through the Python path, for ML-KEM-512, -768 and -1024.
- **The combiner's citation was wrong.** The construction is an SP 800-227 section 4.6.2 two-step KDF
  (equations 13 and 14) over the transcript section 4.6.3 binds. It is not section 4.6.3's
  KeyCombineCCA_H, a single SHA-3 hash over all seven inputs, which the docstrings in Python and the
  browser had named.
- **A nonce range that was disjoint by convention only.** Two channels that share a key are kept
  apart by counter ranges, the responder starting at $`2^{40}`$, and nothing stopped the caller from
  reaching it; with GCM a repeated key and nonce leaks the authentication key (SP 800-38D section
  8.2.1). Each channel now enforces its limit, and the caller's ends where the responder's begins.
- "Matching the NSA hybrid recommendation" is gone from the transport: NSA publishes none, and CNSA
  2.0 does not require hybrid products.
- `docs/pqc-roadmap.md` gains a standards table read on 2026-10-27, and its HQC line is corrected:
  liboqs disables HQC by default since 0.13.0 (GHSA-3rxw-4v8q-9gq5), and NIST has published no draft.

**QRNG.**
- **The health tests loosened themselves on a failing source.** SP 800-90B section 4.4 computes both
  continuous-test cutoffs from the source's ASSESSED min-entropy. Both implementations took it from
  the most-common-value estimate of the very stream under test, so at p(1) = 0.9 the estimate fell to
  about 0.15 bit, the adaptive-proportion cutoff rose to 969 of 1024, and the source passed. The
  cutoffs now come from the configured assessment, 0.9 bit, and the estimate is reported beside it,
  with a flag when it falls below.
- The adaptive-proportion cutoff now follows the standard's own formula,
  $`1 + \mathrm{CRITBINOM}(W, 2^{-H}, 1 - \alpha)`$. The old form landed one below it at three of Table 2's five entropies; all ten values
  of the table now reproduce.
- The seedless extractor's reported ceiling used Eq. 5, the bound for a uniform seed. Its seed is
  itself a simulated weak source, so Giestinhas and Spiller's Eq. 7 applies: 5,898 bits where Eq. 5
  said 7,309. The 4,096 bits delivered were inside both.

**Fibre QKD, both defects fixed by the user's decision.**
- The protocol sends a signal and one weak decoy, so the receiver never measures the vacuum yield.
  Both implementations used Ma, Qi, Zhao and Lo's section 3.4 estimator, which needs it, and fed it
  the model's own 2 x p_dark. They now use section 3.5's Eq. (41). The old figure was 1.3 percent high
  at 50 km, 12.6 percent at 100 km and 40 percent at 120 km, and reached 140.9 km where the paper's
  own one-decoy bound stops at 134.7.
- The run showed one QBER and computed the rate from another: `intrinsic_qber` beside Eq. (11)'s
  E_mu, 6 percent apart at 50 km and 2.8x at 140 km, and the abort test read the smaller. The QBER
  shown is now E_mu, in both languages, and the browser optimiser's private copy of the algebra calls
  the shared function.
- The config's comparison with GYS now compares the vacuum yield like for like (11.8x, not 5.88x),
  and the error-correction efficiency names its source: 1.16 is Cascade at 1 to 5 percent error
  (Lutkenhaus, PRA 61, 052304), and 1.22 is Ma et al.'s choice for GYS, which states none. Park et
  al.'s v2 (2026-10-16) reports 110 kbps at 3.28 percent where v1 said 164.8 kbps.

**Satellite downlink: a sourced Micius set, by the user's decision.**
- The set was called "Micius's published configuration" and was not: the 1.2 m aperture is Yin et
  al.'s stations, not Liao's Xinglong (1 m); the budget had no receiver-optics term, Liao's "~16%",
  about 8 dB; and the dark counts and error floor were 200x and more than 2x Micius's. Too little loss
  and too much noise offset each other, and that produced the page's ~5.5 kbit/s at 800 km.
- Each value is now Liao et al.'s (Nature 549, 43, 2017), and `tests/test_the_satellite_channel_is_sourced.py`
  quotes the sentence beside each one. At 800 km: 34.0 dB of channel loss plus 3.0 dB of detector,
  1.72 kbit/s, QBER 1.17 percent. Not fitted to it, the model gives a sifted 12.2 kbit/s at Micius's
  own $`\mu = 0.8`$ and 645 km, against Liao's ~12.
- The QSDC gap leaves the station optics out, as Qi et al.'s did, and its thresholds are corrected to
  0.0757 at 0 dB, 0.0286 at Qi's $`g = 2.57`$ and about $`5.5 \times 10^{-6}`$ on this downlink. The satellite stage now
  reads its channel from the config; it carried literal copies of three of the values.

**The MPC tier: real parties, then real masking.**
- **It was one party.** The hybrid's non-linear half ran MPyC in-process with its command line
  cleared, which leaves MPyC at $`m = 1`$, $`t = 0`$, $`k = 30`$. A degree-0 share is the value, so the "real
  Shamir secure comparison" computed in the clear and sent nothing, and the communication column was
  256 B per comparison multiplied out. **By the user's decision it is now three parties**, each its
  own process over loopback TCP (`src/qsh/mpc/parties.py`), $`t = 1`$, $`k = 40`$. Measured: 15,120 B per
  secure comparison across the three, the same on every run, 59x the old figure, and about 2.2 ms of
  protocol time each. Each session also spends about 0.25 s starting processes, now reported apart
  from the latency.
- **Its first version hung 2 times in 60 sessions.** A listening port was drawn by binding port 0,
  inside the kernel's ephemeral range, so an outgoing connection could take it first. Reproduced: 5
  of 300 sessions, every one party 1 failing to bind base + 1, the even port connect() draws from.
  Ports now come from below the range: 0 of 300. The waiting loop also stopped polling at the first
  live party, so a dead one was seen only at the timeout; every party is now polled, a failure ends
  the run at once, a lost port is retried, and sessions are serialised.
- **The clocks were skewed.** A quarter of sessions measured about 90 ms more than the rest, one
  connect-retry interval: a party's clock started when its own links were up. One exchange with
  every party now precedes the clock.
- **The conversions gave the key holder every intermediate.** `docs/architecture.md` said "the client
  never holds a plaintext intermediate", the precondition of the weight-recovery attack it cites (IACR
  eprint 2026/1527). The code decrypted each linear output in the clear, added the bias after
  decryption, and opened each ReLU result to all parties. **By the user's decision the conversions are
  now masked**, in the shape of Gazelle's and Delphi's: the server adds a fresh mask inside each
  output's ciphertext, the MPC runs on the client's masked value plus the server's negated mask,
  re-masks its result and opens it to the client alone, and the decision opens only the class index.
  The helper inputs nothing.
- **The masks hide statistically, and each run says how well.** CKKS is approximate, so the masks
  are reals, uniform on $`\pm 2^{30}`$ from the OS CSPRNG. 30 bits is the most 64-bit fixed
  point holds, and costs no precision measured through a CKKS round trip: $`5 \times 10^{-7}`$ at $`2^{30}`$, against $`8 \times 10^{-6}`$
  at $`2^{36}`$ and $`2 \times 10^{-4}`$ at $`2^{40}`$ (Round 84, with every slot masked, 400 draws, worst case: $`8.8 \times 10^{-7}`$ at $`2^{30}`$,
  $`3.8 \times 10^{-5}`$ at $`2^{36}`$ and $`6.3 \times 10^{-4}`$ at $`2^{40}`$, so $`2^{30}`$ is the cheapest rather than free). A run reports the number of masked values, its largest, and the bound
  $`n \times B / 2^{30}`$ on what the key holder's view gives away: $`9 \times 10^{-8}`$ or less on the benchmark rows, about $`2 \times 10^{-7}`$
  on the test CNNs. Every decision tested matches plaintext, on TenSEAL and OpenFHE. Semi-honest, and
  a client and helper who pool their shares recover the server's masks; the architecture document
  says so, and `docs/threat-model.md` now lists the tier among its trust assumptions, which it did
  not name before.
- **What the counts and the cost model said.** The argmax over k classes was counted as k
  comparisons; MPyC runs k - 1. The projection added a max-pool layer's per-window cost once per
  layer, under a comment promising a scaling that never followed. The browser's cost-model row,
  labelled "ckks + mpyc-shamir", charged 256 B and 1.6 ms per comparison from no stated source; it now
  charges the measured 15,120 B and 2.2 ms, and the Python side's second copy of 256 is gone.
- The README's benchmark table is re-measured with the masked tier (medium: 267 ms, 252 KB, where it
  printed 243 ms and ~4.5 KB) and explains its MPC columns.

**HE and QSMPC.** The HE cap comment now quotes Bossuat et al.'s 2024 table (IACR CiC 1(4), Table 5.2).
The QSMPC stage's threshold was a literal, min(3, n), beside an unread config key; it reads the key.

**Gates.**
- `tests/test_mpc.py`: each party's job file holds only its own inputs; the key holder decrypts only
  masked values (median above $`2^{20}`$, against intermediates below 2); the parties' shares sum to the
  true intermediate; each run reports the masks' bound; a mask too wide for the fixed point is
  refused; ports come from below the ephemeral range; a party that cannot bind ends the run at once;
  a lost port costs one more attempt; protocol time excludes start-up.
- `tests/test_the_cost_model_is_the_mpc_tier_measured.py`: each masked secure operation sends, per
  comparison, what the cost model charges, within 2 percent, at the shipped settings; the hybrid's
  count, the projection's count and the bytes on the wire agree.
- `tests/test_the_decoy_bound_is_the_one_decoy_bound.py`, `tests/test_the_satellite_channel_is_sourced.py`,
  `tests/test_health_tests_use_the_assessed_entropy.py`, and new cases in `tests/test_pqc.py`.

**Found by CI: a timing assertion that measured the runner.** `test_medical_cnn_runs_genuine_conv`
asserted that the convolution's FHE time exceeded the MPC time, true while the MPC was one in-process
party. With three real parties it passed on the pull-request run and failed on the push run of the
same commit: 2,421 ms against 2,868 ms on a two-core runner, where three party processes share two
cores, against 1,460 ms and 475 ms on the 20-core development box. The test now asserts the work
instead, every convolution output's ReLU run under MPC and the masked path taken, and the README's
"the conv cost dominates" names the machine it was measured on ($`14 \times 14`$: 4.6 s against 2.0 s).

**Walked on the deploy (2b70f2d, `index-D7qL8NgB.js`), in fresh tabs, after the two deploys of this
round.** The first deploy (892c43b) was walked too, and the page showed two defects; both are fixed
in 2b70f2d and were re-walked.
- **Found on the page: the satellite's per-pulse rate had lost its digits.** Six sites, in both
  languages, emitted it at six decimals, which held the downlink's $`1.723 \times 10^{-5}`$ to two significant
  figures, so the control-plane panel printed "1.700e-5" beside a measured 1723 bit/s. Nine decimals
  at every site now (the one-rounding gate holds them equal), and the display sites format to four
  significant figures.
- **Found on the page: the QSDC verdict named one loss and a g from another.** It read "at 34 dB channel
  loss (g=807.63, detector included)", and 807.63 is 29.1 dB: since this round g leaves out the
  station optics, as Qi et al.'s did. The label now says "the detector in, the station optics out", and
  the log names the 29.1 dB for what it is. Two comments still quoted the old budget's $`g = 15.8`$,
  $`C_s = -3.70`$ and 0.65 dB; recomputed, they are 12.6, -1.01 and about 4.8 dB.
- Telecom (fibre, 50 km): "secure fraction per pulse 1.952e-3 bit/pulse, this run's one-decoy bound",
  citing section 3.5, Eq. (41); the run's QBER 0.0160 and 39,033 secure bits; the local Python bound
  gives $`1.9517 \times 10^{-3}`$ at E_mu 0.0161. `/validations` "Run BB84" reads 0.016, 0.001952 and 39,033.
- Satellite (800 km): $`1.723 \times 10^{-5}`$ bit/pulse, 1723 bit/s, 344 secure bits, a sampled QBER of 0.0102
  against the model's 0.0117; QSDC NOT AVAILABLE with $`C_s = -123.39`$ and no eavesdropper, the link budget
  named as the limit.
- QRNG: "cutoffs at the assessed 0.9 bit/sample; this stream's estimate 0.97", repetition count 16 of
  24 and adaptive proportion 545 of 625, the two cutoffs SP 800-90B gives at $`H = 0.9`$.
- E91 on `/orchestration`: $`S = 2.66`$ at a model QBER of 0.0297, which is $`2\sqrt{2}\,(1 - 2Q)`$; 145,722
  secure bits.
- Finance and medical: the measured branch ran (node-seal CKKS with Polytune), 922.48 KB at two
  classes as before, and the medical student's encrypted convolution ran on its published weights;
  every published model's re-scoring PASSED.
- Cross-origin isolated; no horizontal overflow; console: no errors, only "Failed to create WebGPU
  Context Provider" warnings, expected in a browser without WebGPU.


## Round 76: the fibre detector set, sourced, and the dead time that comes with a 1 GHz clock

**Stacked on Round 75**, all held by decision. This round changes what the fibre pages compute: the
detector set behind every fibre key rate, the clock the bit/s figures use, a dead-time correction
those rates now carry, and the seed of the QRNG's seeded Toeplitz extractor.

**Why this order.** By the user's choice after Round 75: the remaining fibre parameters, which the
config called "modelling choices", and the seeded extractor's seed, both carried from the Round 75
review.

**The old set matched no source, and leaned one way.** Efficiency 0.25, $`10^{-5}`$ dark counts per gate, a
1.5 percent error floor, and a 100 MHz clock borrowed from a 2 km free-space paper. Against the 50 km
experiment the config already cited for its block size (Lucamarini et al., Opt. Express 21, 24550
(2013): 20.5 percent, $`2.1 \times 10^{-5}`$ per gate, QBER 4.26 percent, 1 GHz), the model detected 2.2x the paper's
counts and its per-pulse rate was 3.1x the paper's BB84 rate. Read for comparison and not adopted:
Lucamarini (three intensities; under this project's 1-decoy finite-key analysis its noise needs $`7 \times 10^{8}`$
to $`2 \times 10^{9}`$ pulses for any key), Boaron et al. 2018 (421 km, ultra-low-loss fibre), Grunenfelder et al.
2023 (64 Mbps at 2.5 GHz, which is the uncited "64 Mbps fibre demonstration" an old comment quoted)
and Yuan et al. 2018 (InGaAs at 1 GHz).

**By the user's decision the set is Rusca et al. 2018's**, the stated parameters of the paper whose
1-decoy finite-key bound `qsh/qkd/finite_key.py` implements, and which a test already used to check
it against that paper's Table I: efficiency 0.5, $`10^{-8}`$ dark counts per gate, a 1 percent error floor,
1 GHz, 0.2 dB/km. A simulation set (SNSPDs), not a measured link, and the page says so.
`tests/test_the_fibre_set_is_rusca_2018.py` quotes the sentence beside each value.

**The dead time is modelled, because at 1 GHz it is not a detail.** Their SNSPDs have a 100 ns dead
time, corrected by their Eq. (B3), $`c = 1 / (1 + R P t_{\mathrm{DT}})`$. `qkd/channel.py::dead_time_factor` and its
browser twin implement the non-paralysable form, with two departures stated in the code: P is taken
before the correction (as printed, (B3) is implicit), and it counts every click rather than (B3)'s
Z-basis sum, because a detector is dead after any click; at this project's symmetric bases that is the
conservative side. On the 50 km default the factor is 0.625: 37 percent of the detections go. Both
languages' BB84 runs, the E91 runs, the finite-key counts and the browser optimiser's surrogate charge
it, so the optimiser no longer sees a brighter signal as free. The downlink keeps none: Liao et al.
state no dead time, and at its $`1.7 \times 10^{3}`$ detections per second it would cost under 0.1 percent.

**What the fibre pages now show.** At 50 km: $`2.853 \times 10^{-3}`$ bit/pulse with the dead time ($`4.565 \times 10^{-3}`$
without), the QBER at the 1 percent floor, 57,068 secure bits in a $`2 \times 10^{7}`$-pulse block, 2.85 Mbit/s at
1 GHz. The asymptotic bound reaches zero at 301.8 km (134.7 km on the old set). The finite-key
threshold falls from $`1.41 \times 10^{7}`$ pulses to $`5.88 \times 10^{6}`$, so the shipped block clears it 3.4x, and Round 46's
two-million-pulse block still carries no composable key (the single-photon bound is now positive,
about 225 counts, and the key about -607 bits). The intensities did not move: the shipped pair is
within 0.6 percent of this channel's own finite-key optimum (0.319 / 0.129).

**Found on the way: Python's channel kept its own copy of the old set.** `ChannelParams` carried the
literals 0.25, $`10^{-5}`$ and 0.015 as defaults, and the fibre stage of `orchestration/stages.py` builds its
channel from three config keys and lets the other two default. The browser reads config, so this
round's change would have moved the browser and left the Python stage on the old detectors. The
defaults are now read from the config, `FreeSpaceParams`' too, and a downlink built without a clock
or a dead time takes its own rather than the fibre's. `config.yaml`, which shadows the dataclass,
moves with it.

**The seeded Toeplitz extractor's seed was a function of its source.** The Leftover Hash Lemma bounds
the output for a seed independent of the raw bits. Python passed the run's seed to the extractor,
whose `default_rng(seed)` re-drew the matrix from the state that had just drawn the raw bits. The
browser continued the raw draw's generator, `Math.random` when unseeded. Both now take the matrix
from `seed + 2`, or from the OS or browser CSPRNG when the run is unseeded.

**Also corrected.** The fibre clock's comment and the Parameters panel credited the 100 MHz to the
free-space paper; the satellite clock's comment still did after Round 75 had sourced it from Liao.
The control-plane panel now names each link's own source.

**Gates.** `tests/test_the_fibre_set_is_rusca_2018.py` (each value quoted; defaults from config; a
downlink's own clock and dead time; the factor's form and its scaling with the clock; the rate the
bound times the factor; the browser charging the same, to $`10^{-9}`$). `tests/test_the_extractor_seed_is_its_own_stream.py`.
Two tests that pinned the old channel's numbers are re-derived: the shipped-block claim and the
distances at which the one-decoy bound falls below the known-Y0 estimate (now 200 to 280 km, where
$`10^{-8}`$ dark counts start to matter).

**Walked on the deploy (dd3ff5d, `index-CUM0_NPs.js`), in fresh tabs, after the two deploys of this
round.**
- Telecom, 50 km: QBER 0.0099, 57,068 secure bits, $`2.853 \times 10^{-3}`$ bit/pulse and 2,853,421 bit/s, the
  figures `run_bb84` gives locally; the clock row names Rusca et al.'s 1 GHz as a simulation set.
- **Found on the page: the rate's sources named the bound alone.** The secret-key-rate fact and the
  control-plane panel cited Eq. (41) beside a figure that is that bound on dead-time-corrected gains.
  Both now say so on the fibre pages, with Eq. (B3); the downlink shows no such note.
- The clock is part of the model now, and the page shows it: Source rate 100 MHz gives $`4.307 \times 10^{-3}`$
  bit/pulse, 430,676 bit/s and 86,135 secure bits, the factor going from 0.625 to 0.943 as predicted.
- Satellite: unchanged at $`1.723 \times 10^{-5}`$ bit/pulse, 1,723 bit/s and 344 bits, its clock credited to Liao.
- E91 on `/orchestration`: $`S = 2.69`$ at a model QBER of 0.0247, $`2\sqrt{2}\,(1 - 2Q)`$; 91,303 secure bits.
- Cross-origin isolated; console: no errors, only "Failed to create WebGPU Context Provider".

**A CI fragility removed.** `npm ci` failed twice on one commit in Round 75, a Python job and a web
job, both on `onnxruntime-node`'s install script timing out on api.nuget.org. The package is pulled in
by `@huggingface/transformers`, nothing here imports it, and the download is only its CUDA binaries;
its CPU ones are bundled. CI and the web image now set `ONNXRUNTIME_NODE_INSTALL=skip`, the switch the
package documents.


## Round 77: the satellite atmosphere, the pass, and the network beyond the horizon

**Stacked on Round 76**, all held by decision. This round changes what the satellite page computes:
the atmosphere now scales with elevation, there is no link below a minimum elevation or past the
horizon, the satellite runs Micius's own source, every link is a sourced template, and a Network tab
models what carries a key past the horizon.

**Why this order.** By the user's choice after Round 76: the satellite atmosphere, which the config
held at a fixed 5 dB at every range while Liao et al.'s own pass fell "because of the increase of both
the physically separated distance and the effective thickness of the atmosphere near the earth at
smaller elevation angles".

**The atmosphere scales by air mass.** The loss is a value at a reference slant range (Liao's 3-8 dB
is stated at 1200 km), scaled by the Kasten and Young (1989) air mass at the elevation the range
implies for the orbit (500 km) and the station (890 m). Anchoring at a range makes the station's
pressure correction cancel. Implemented in both languages (`channel.py::atmospheric_loss_db`,
`quantumSim.ts::atmosphericLossDb`).

**The check it replaced was not like-for-like, and the anchor changed because of it.** Round 75
compared Liao's "~12 kbit/s at 645 km" with half of every detection at $`\mu = 0.8`$, as if every pulse
were a signal, and found 12.2. Liao sent "probabilities of 50%, 25%, and 25%" and counted signal
states only: 1,671,072 sifted of 3,551,136 detections is 0.47057, against 0.47059 for signal-only
sifting and 0.5 for all states. The user had chosen the 8 dB upper value on the old comparison; shown
the corrected one, the user chose the 5.5 dB midpoint as the default and kept 8 dB as a template.

    anchor   detections over the pass    sifted at 645 km      at 1200 km          645 -> 1200 km
    5.5 dB   3,519,419  (-0.9%)          10,881 (-0.43 dB)     1,572 (+1.96 dB)    8.41 dB
    8.0 dB   2,558,442  (-28.0%)          8,392 (-1.55 dB)       885 (-0.54 dB)    9.78 dB
    Liao     3,551,136                   ~12 kbit/s             ~1 kbit/s          10.79 dB

Neither anchor fits both the pass total and its slope. A second Micius pass says the same: over
Zvenigorod (Khmelev et al. 2023) the model gives -0.3 dB at 600 km and +1.75 dB at 1,100 km. On both,
the measured rate falls about 2 dB further than diffraction and air mass predict; Khmelev et al.
attribute their own misfit to pointing. The model carries no such term, and the page and the tests
state the shortfall rather than tune it away.

**No link below the minimum elevation, and none past the horizon.** Liao: "A single-orbit experiment
ends when the satellite reaches 10 deg elevation angle"; Sidhu et al. (2026) impose the same 10
degrees. At 500 km that is a slant range of 1,692 km; the horizon is 2,571. The cut is a control. A
run out of view says why instead of printing an infinite loss, in both stages and both languages.

**Micius's own source.** The satellite ran the fibre page's finite-key optimum (0.3416 / 0.1417). It
now runs Liao's "mu_s=0.8, mu_1=0.1, mu_2=0" at 50 / 25 / 25. Because the vacuum state is sent its
yield is measured, so the bound is Ma et al. 2005's Vacuum+Weak estimate (Eqs. 34 and 37) - the form
this project used for every link until Round 75, right exactly when the vacuum is sent - and the
one-decoy Eq. (41) remains for links that send none. At 800 km: 32.21 dB, $`3.3559 \times 10^{-5}`$ bit/pulse
(one decoy: $`3.3205 \times 10^{-5}`$), 671 secure bits in the $`2 \times 10^{7}`$-pulse block (344 before).

**Every link is a template, by the user's request.** One JSON file per link under
`src/qsh/config/profiles/` (`downlink/`, `isl/`), every value with the source's words or a stated
assumption, refused at load otherwise; exported to the browser and offered by the Parameters panel,
which loads a profile's values into the controls. Shipped: Micius to Xinglong at the midpoint, at the
upper value, and without its vacuum; Micius to Zvenigorod with its fitted 0.88 dB clear-sky zenith
atmosphere; Micius-type inter-satellite terminals and Naughton et al.'s 80 mm CubeSat terminals (with
Micius's source, stated). Read and not adopted: Jinan-1 (no dark counts, atmosphere or pointing
stated, so its own pass would be a circular check) and Gandara Gandara et al. 2026 (an elevation
axis that behaves as a zenith angle).

**The Network tab (the user's choice of two tabs).** Three models on the Downlink tab's own bound:
- A pass over one station, integrated along a circular orbit, checked against Liao's 19 December
  2016 pass counted the way Liao counted it: 276.5 s against 273, 3,519,418 detections (-0.9%),
  1,655,574 sifted bits (-0.9%), and 462 kbit of asymptotic key over the signal pulses against
  Liao's finite-key 300,939.
- The trusted relay Micius flew (Liao et al. 2018): the paper's coordinates give 7,621 km Xinglong to
  Graz (stated 7,600) and 2,524 to Nanshan (2,500); one satellite's footprint at 10 degrees is 3,122
  km, so the key has to be carried; the relayed key is the shorter of the two; a sun-synchronous orbit
  makes the wait the longitude difference, 6.8 hours; the XOR runs on real random keys.
- A string-of-pearls plane (Vergoossen et al. 2019): neighbour distance, the line of sight's height
  above the ground (10 satellites at 500 km are the fewest that clear 100 km), the shared shadow at a
  beta angle, and a link running the same bound with no atmosphere. With Micius-type terminals a
  10-satellite plane makes 42 kbit per link per day; the CubeSat terminals make none at that spacing.
Keys on this tab count the signal pulses, the figure comparable with a measured key; the Downlink
tab's rate keeps the project's asymptotic convention, every pulse at the signal intensity.

**Found on the way.**
- A downlink built as `ChannelParams(distance_km=..., free_space=FreeSpaceParams())` took the FIBRE
  detectors ($`10^{-8}`$ dark counts against Liao's $`5 \times 10^{-8}`$); three tests built one. The range and detectors
  now resolve per link, as the clock and dead time already did.
- The Python optimiser's baseline and the browser's both used the fibre's intensities on the
  satellite. Both now start from the link's own source and keep its vacuum flag.
- Liao et al. 2018's "final key length ranging from 400 kb to 833 kb" is each station's total over
  its listed passes, not a per-pass figure (61 to 398 kb per pass).
- The downlink's 3D view said "the model uses slant range alone"; it now draws the model's own
  orbit, elevation and minimum-elevation arc. The range chart drew the default link whatever profile
  was selected; it now draws the run's.
- One test handed a bundle to `node -e`; the bundle passed Linux's 128 KiB single-argument limit
  once the profiles were added to the browser config. It writes a file now.

**Gates.** `tests/test_the_satellite_channel_is_sourced.py` (rewritten: Liao's values quoted, the
air-mass budget, the cut, the stage reading the profile, the Vacuum+Weak rate, Liao's signal-state
counting, the pass like-for-like, the upper-value template), `tests/test_link_profiles_are_sourced.py`
(every value sourced, the default equal to the config, the baked export current, both languages
building the same link and rate from every downlink profile),
`tests/test_satellite_network_is_checked.py` (the browser's network model against Liao 2017, Khmelev
2023, Liao 2018 and closed-form geometry). `web/scripts/check_qkd.mjs` gains the cut and the
Vacuum+Weak rate rebuilt by hand. Full suite green; every web check and the build green.

**Walked locally on a client-only build** (the deploy walk follows). Satellite at 800 km: 35.84
degrees, 32.2 dB, $`3.3559 \times 10^{-5}`$ bit/pulse, 3,356 bit/s, 671 bits, the bound named as Vacuum+Weak; at
1700 km: 9.89 degrees, no link, both stages explaining it and the tagged-fraction row withheld, no
"Infinity" or "NaN" on the page; the Zvenigorod profile loads 0.88 / 0 / 20 into the controls and
runs at 30.9 dB and 1,151 bits; the Network tab's tables match the model to the bit; the XOR demo
recovers K_B; console clean. The preview browser has no WebGL, so the 3D fallback was seen there.


**Walked on the deploy (5df3198, `index-3ryXaOPV.js`), in a fresh Chrome tab** - cross-origin
isolated, with WebGL, so the 3D views were seen drawn for the first time.
- Satellite at 800 km: 35.84 degrees, 32.2 dB, QBER 0.0104, 671 secure bits, 3,356 bit/s, the rate's
  source named as the Vacuum+Weak bound, a tagged fraction of 795.62 at mu 0.8, and QSDC not
  available at 27.3 dB from Eve to Bob's detector - the figures `run_bb84` gives locally.
- 1700 km: "no link at 1700 km: at 9.9 deg elevation, below the 10 deg minimum", 0 bits, no
  "Infinity" or "NaN" anywhere; Min elevation 5 brings the link back at 46.1 dB and 22 bits.
- Decoy states "one decoy, no vacuum": 664 bits and 3,320 bit/s, the source naming Eq. (41).
- The Zvenigorod profile loads 0.88 / 0 / 20 and the vacuum into the controls and runs at 30.9 dB,
  35.91 degrees and 1,151 bits; choosing Micius again loads 5.5 / 3 / 10.
- The Network tab, as locally: the Liao table +1.3 / -0.9 / -0.9 percent and 462,290 asymptotic bits
  against 300,939; the relay at 7,621 km, 493.7 kbit and 6.8 hours, two pass pairs for 100 kB; the
  XOR demo recovering K_B on fresh keys; the plane at 4,247 km, 164 km, 54.0 dB, 1.8 bit/s and 42.3
  kbit a day; the CubeSat terminals loading 0.0746 m and 8.63 urad and making no key.
- Telecom unchanged: $`2.853421 \times 10^{-3}`$ bit/pulse, 57,068 bits, 2,853,421 bit/s. Console: no errors.
- **Found on the page: both 3D views were framed for a whole Earth.** The downlink's pass was a sliver
  at the top of the sphere, and the constellation's ring was seen edge-on with half of it behind the
  Earth, its shadow and visible arcs too dark to find. Both now have face-on cameras (the downlink
  over the station, the plane through a long lens, which is nearly orthographic), the arcs drawn as
  tubes, and the downlink drawn for the run's own station height, so its caption reads the run's
  35.8 degrees where it read 35.9 for a station at sea level.

**Redeployed 6a0250d (`index-B9GhVkOm.js`) and walked again in Chrome.** The downlink view over the
station, its caption at 35.8 degrees; the plane face-on with all ten satellites, the shadow band and
the station's arc, and the links turning red at nine satellites; console clean.

**GitHub Actions did not run this round.** Every job of both runs, on both pushed commits, was "not
started because recent account payments have failed or your spending limit needs to be increased".
That is the account owner's to clear, and the jobs never reached a step. Until it is, the record of CI
for this round is `scripts/ci_local.sh`: all 18 blocking gates pass on 6a0250d.


## Round 78: rates per pulse sent, the model against every Micius night, and two options verified first

**Stacked on Round 77**, all held by decision. Three user choices after Round 77: count every rate
per pulse SENT; verify a sourced loss term that grows at low elevation; verify Jinan-1 as a template;
add each only if it holds up.

**Per pulse sent.** The decoy bound is per SIGNAL pulse, and both sources here send their signal on
half their pulses, so every rate read twice what such a source makes. Both languages' BB84 now
multiply by the signal share and sift signal pulses only (as Liao et al. count theirs); the non-decoy
counterfactual stays on the same pulse schedule, so it remains at or below the decoy bound. Fibre at
50 km: $`1.4267 \times 10^{-3}`$ bit/pulse, 28,534 bits in the block, 1.43 Mbit/s at 1 GHz ($`2.853 \times 10^{-3}`$ per signal
pulse). Satellite at 800 km: $`1.678 \times 10^{-5}`$ bit/pulse, 335 bits. The Network tab's separate signal-share
figure folded into the one convention. The 8 dB upper-value profile now makes 239 bits, below the 256
a session key needs; the Jinan-1 profile 211 in the $`2 \times 10^{7}`$-pulse block, which is 32 ms at its 625 MHz.

**Found with it: the control-plane panel named the wrong bound.** It printed the one-decoy Eq. (41)
on every run - the satellite's Vacuum+Weak runs since Round 77 and E91 runs, which have no decoy
states - and its tooltip compared the run with Li et al.'s measured $`8.88 \times 10^{-3}`$ bit/pulse by a literal
"3.8x" no run had matched since Round 76. Both QKD stages in both languages now report the decoy
states they ran (`qkd_decoy_states`), and the panel names that bound and computes the ratio (6.2x on
fibre at 50 km).

**The low-elevation term, verified: not added as a default.** A research pass ranked seven candidate
terms with their sources. None closes the gap on both measured passes:
- Khmelev et al.'s own figure shows the model fitting the whole rising half of the Zvenigorod pass and
  missing only the falling half (about 1.6 dB low by the end, 1.2 dB at 29 degrees where the rising
  half fits) - so that residual is not elevation;
- Liao's own figures put the fall from 645 to 1200 km at 9.1 to 11.5 dB, not a firm 10.8, so the gap
  there is 0.7 to 3.1 dB;
- downlink beam wander and scintillation are negligible (Liorni et al. 2019, Vasylyev et al. 2019,
  Lu et al. 2022 say so), pointing loss is constant in the far field, and single-mode coupling does not
  apply to these multimode receivers.

**The model against all 23 Micius nights.** Liao et al.'s Extended Data Table 2 lists every pass over
Xinglong with its shortest range and peak sifted rate. At each shortest range the default link's
peak is centred on them - median -0.03 dB, standard deviation 2.4 dB, 11 of 23 above - and the 8 dB
profile sits 0.9 dB conservative (14 of 23 above). Nights at nearly the same geometry differ by 2.5
dB (645 km: 14.1 kHz; 642 km: 7.9 kHz). The table ships as a validation set,
`src/qsh/config/validation/`, read by `tests/test_the_model_sits_among_micius_nights.py` and drawn on
the Network tab against the model.

**The optional turbulence coupling, by the user's choice.** The best-sourced term: the seeing-limited
image of the satellite, 0.98 lambda / r0 across, with r0 shrinking as sin(elevation)^(3/5) (Liu et
al., arXiv:1505.05436, Eqs. 1-2, at Xinglong's LAMOST site), overfilling the receiver's field stop.
Applied relative to the zenith, because the measured 16 percent optics already include the coupling
there, and counted as station optics, so QSDC's Eve gap leaves it out. Xinglong's 2014 DIMM median
seeing is 1.7 arcsec (Zhang et al., arXiv:1601.08114); its field stop is unpublished, so the
`micius_2017_field_stop` template assumes 10 urad, which steepens Liao's pass from 8.4 to 9.6 dB.
Off by default (0), in both languages, with a control.

**Jinan-1, verified: a template with one calibrated constant.** Li et al. (Nature 2025) state the
orbit, the 280 mm station, the 9-10 urad Gaussian divergence (6.72 urad in this model's top-hat law),
625 MHz, 0.8 / 0.1 / 0.001 at 50 / 25 / 25, 60 percent detectors and a 49 percent indoor efficiency,
but not the atmosphere, pointing loss, background or transmit optics; those come from other sources
(Khmelev's 0.88 dB clear sky; Lu et al.'s pointing formula on its tracking error; the pass's own
off-signal counts) and are marked. Built from those values the model over-predicts the 25 September
2022 pass's peak count rate by 3.67 dB, so the station efficiency is calibrated to it (0.168). What
the pass then checks independently is the fall with elevation: 6.90 dB predicted against 6.62
measured to 13.9 degrees, 8.65 against 8.51 to 11.0. On four Jinan passes the model's asymptotic key
exceeds every published finite key, by 2.9x to 5.1x; the paper's sifted packets are a quarter of
its detections and it does not say which states they count, so part of that factor may be protocol.

**Kept as it is: Liao's own diffraction budget.** Liao's measured far field (Extended Data Fig. 5c, a
$`9 \times 11`$ urad Gaussian) would give about 3 dB less diffraction than the 22 dB at 1200 km the paper
budgets and this model uses; adopting it would need an atmosphere outside Liao's own 3-8 dB to keep the
nights centred. Recorded rather than adopted, by the user's choice.

**Gates.** `tests/test_the_model_sits_among_micius_nights.py` (the 23 nights in both languages, the
coupling term's closed form and twin, the field-stop template's slope, Jinan-1's calibration, slope
and keys); the convention's identities in `tests/test_the_fibre_set_is_rusca_2018.py`,
`tests/test_the_browser_computes_the_bound_the_page_names.py`,
`tests/test_the_satellite_channel_is_sourced.py` and `tests/test_satellite_network_is_checked.py`.
Full suite and every web check green.

**Walked locally on a client-only build in Chrome.** The Network tab's nights chart (median -0.03 dB,
2.4 dB, 11 of 23); Jinan-1 loading 0.88 / 0.809 / 10 / 625 MHz and running at 35.7 dB and 6,620 bit/s;
the field-stop template loading 10 urad and running at 32.5 dB with QSDC's Eve gap still 27.3 dB;
console clean.

**Walked on the deploy (0544a16, `index-B_Yc3msc.js`), in Chrome.** Satellite at 800 km: 32.2 dB,
335 bits, 1,678 bit/s, `qkd_decoy_states` "vacuum + one decoy", the facts row "per pulse sent" and the
control plane naming the Vacuum+Weak bound with Eqs. (34) and (37); the Network tab's nights at -0.03
dB and 2.4 dB, its other figures as before. Telecom at 50 km: $`1.426711 \times 10^{-3}`$ bit/pulse, 28,534 bits,
1,426,711 bit/s, the one-decoy bound with the dead-time note, and the tooltip's ratio to Li et al.
computed at 6.2x. E91: "none (entangled source)", the E91 fraction named, CHSH S 2.69. Console clean,
no "Infinity" or "NaN". **Found on the page:** the E91 row still said "only the signal pulses carry
key", a decoy clause on a protocol with none, and its source cell cited the decoy-state paper (Ma,
Qi, Zhao & Lo 2005) for it. It now says every pair counts and cites Ma, Fung & Lo, Phys. Rev. A 76,
012307 (2007), as the facts row already did; each bound carries its own paper.


## Round 79: the satellite's key as a finite key over a pass, and two errors in the one-decoy bound

**On main.** Rounds 65 to 78 (PRs #65 to #74) merged in order, each after its own CI passed, by the
user's choice; the demo was returned to main (016d346, `index-Di40bz55.js`) and checked live: 335
bits, $`1.678 \times 10^{-5}`$ per pulse sent and the Vacuum+Weak bound named on the satellite page. Two user choices
then: a finite-key length for the downlink with Lim et al.'s vacuum+weak analysis, validated against
published figures and checked on Liao's pass without fitting; and a block chosen by the published
practice between seconds at the page's range and a whole pass, with other options allowed.

**The block, decided by the practice: one pass.** A research pass read the flown experiments. Each
computes its finite key over one pass - Micius (Liao et al. 2017: 273 s, 300,939 bits at $`10^{-9}`$; 2018,
each pass separately), Tiangong-2 (143 s, 13,119 bits), the Micius-Zvenigorod session (629,000 bits
with Chernoff bounds) - or over fixed blocks inside one orbit summed per orbit (Jinan-1, Li et al.
2025: 500-kbit privacy-amplification blocks). None computes one on seconds of a low-orbit pass. So the
default block is one pass peaking at the page's range, from the 10 degree mask up and back down;
pooled passes (Sidhu et al. 2022: a system with no key from one pass makes one from several, and M
pooled passes carry at least M times one pass's key) and a time held at one range are offered beside
it, with the security parameter (`QKDConfig.free_space_block*`, controls on the page).

**The bound: Lim et al. 2014, for the source Micius flew.** `finite_key.vacuum_decoy_key_length` and
its twin `finiteKey.ts` implement Eqs. (1) to (5) on COUNTS, so a pass whose loss changes by ten dB
from its top to its edge is the sum of its seconds; `qkd/satellite_pass.py` is the browser's
`simulatePass` step for step. A source without the vacuum keeps Rusca et al.'s 1-decoy bound. Checked
against Rusca et al.'s Table I 2-decoy rows, optimised over the variables they optimise with mu3 =
$`10^{-6}`$: 0.47 and 0.41 of the 26 and 46 dB rows at $`n_Z = 10^{7}`$, 0.49 and 0.44 at $`10^{9}`$, always below; the
ratio of the two protocols, which cancels the shared channel model, within 15 percent of the paper's
at all four cells, the 1-decoy protocol winning as in the paper; and the optimum's vacuum share above
the 11 percent Rusca et al. report.

**Found by writing it: two errors in the one-decoy bound, both on the safe side.**
- The phase-error constant in (A21) is 21 squared in both papers' rendered pages; the code had 2 to
  the 21st, from a text extraction that reads "212". It sat inside a log2 and inflated gamma by about
  a tenth.
- (A16) bounds the vacuum by "the errors relative to one intensity" without naming it. The code used
  the signal's, with no reason recorded; the decoy's is tighter at every row of Table I and on the
  shipped fibre, and the paper says its choice "proved to give the best SKR". Adopted as a fixed
  choice, so the concentration inequalities its budget counts are unchanged; the choice is an
  inference from that sentence, and recorded as one.
- Together: the 1-decoy reproduction of Table I moved from 0.45 / 0.39 / 0.16 at 26 / 46 / 56 dB to
  0.53 / 0.47 / 0.26; the shipped fibre's positive-key threshold from $`5.88 \times 10^{6}`$ pulses to $`4.78 \times 10^{6}`$, which
  the $`2 \times 10^{7}`$ block clears 4.2x; the two-parameter optimum to mu 0.375, nu 0.129 at $`4.64 \times 10^{6}`$, with the
  shipped pair within 3 percent, so the intensities stay; the full optimum to $`3.10 \times 10^{6}`$ at p_signal
  0.168. The $`2 \times 10^{6}`$-pulse block still carries no key. A 60-case snapshot of the bound was identical
  before and after the refactor to counts.

**Checked on flown passes, with nothing fitted.**
- Liao's 19 December 2016 pass at $`10^{-9}`$: 164,183 bits, 0.55 of the published 300,939. Liao et al. do
  not name their analysis; they allow for intensity fluctuations below 5 percent and correct errors
  with a Hamming code, neither modelled.
- Khmelev et al.'s Zvenigorod session: 354,672 bits, 0.56 of their 629,000 at f_EC 1.16, and 0.51 at
  their own stated 1.44. The same fraction on two passes puts the gap in the analysis (Hoeffding
  here, Chernoff there), not the channel.
- Jinan-1's four published passes: the finite key is 1.14 to 2.38 times the published one, 1.14 on
  the pass whose count rate fixed the profile's one calibrated constant; the other windows are not
  published.
- The motivating number did not survive the fix: before the two corrections the 1-decoy bound found
  no key on Liao's pass (-7,172 bits); after them it finds 152,598 with the vacuum's quarter unused,
  and the vacuum adds 8 percent. The documents say that.

**The page.** The satellite's key material is the block's finite key: 91,475 bits for a pass peaking
at 800 km (35.84 degrees, 408.5 s), mixed into the session; the sampled fifth of a second at the
range still measures the QBER and decides the abort, and the per-pulse rate is unchanged. Two pooled
passes: 228,689 bits. Ten seconds at 800 km: none, with the warning that 33 s would carry a key. The
Network tab gives each pass's finite key and the Liao table a finite row (-45.4 percent). E91 keeps
its asymptotic key and dims the block controls with the reason.

**Found along the way.**
- The control plane divided a pass-sized key budget by the sampled run's 0.2 s, which drove eskr to
  zero; it now takes the block's pulses, 408.5 s of channel time, and eskr reads 1,622 bit/s.
- Before any run its per-pulse row read "this run's one-decoy bound" on a page whose source sends the
  vacuum (found live on main); it now reads "not yet run", and the rate tooltip no longer says no
  finite-key correction is applied anywhere.
- Switching the vacuum ON for the one-decoy profile gave a source that sent no vacuum pulses and a
  bound that credited their measured yield, accepted silently since Round 77 and found by the new
  cross-language test; the switch now holds only where the profile sends the vacuum, and the option
  is disabled there with its reason.
- Round 78's entry above credited the LAMOST turbulence relations to "Wang et al."; corrected to Liu
  et al., as the code and references already had it.

**Gates.** `tests/test_the_vacuum_decoy_bound_is_lim_2014.py` (Table I's 2-decoy rows, the protocol
ratio, the vacuum share, Liao's pass against both bounds, pooling, the 21 squared constant);
`tests/test_the_satellite_block_is_a_pass.py` (both languages' block, bound and pass to $`10^{-9}`$ over
every profile, both decoy settings and every block kind; the stage's key; pooling; seconds; the
abort; Khmelev's and Jinan-1's passes); the moved figures in
`tests/test_finite_key_reproduces_the_published_table.py`. Full suite green.

**Walked locally on a client-only build in Chrome.** The controls and their dimming; 91,475 bits over
one pass with 408.5 s of channel time and eskr 1,622; 228,689 bits for two passes; 0 bits and the
33 s warning for ten seconds; the Network tab's 177.5 kbit finite key for Liao's geometry from the
mask, a pass peaking at 11 degrees needing 10 passes pooled, the Liao row at 164,183; the one-decoy
profile's vacuum option disabled; console clean.

**Walked on the deploy (c4ae533, `index-kIMQHozN.js`), in Chrome.** Satellite at 800 km: "not yet run"
before the run; then 91,475 bits, "composable finite key over one pass peaking at 35.84 deg
elevation, 408.5 s of link time: Lim et al. 2014 (vacuum + weak decoy), eps_sec 1e-9", the per-pulse
rate unchanged at $`1.678 \times 10^{-5}`$, the control plane at 408.5 s of channel time with skr 1,678, eskr 1,622
and a budget of 68,606 bits. The security parameter at $`10^{-10}`$: 87,815 bits. Two pooled passes:
228,689 bits over 816.9 s. Ten seconds at the range: 0 bits and the 33 s warning. The Network tab:
177.5 kbit for the pass from the mask, the Liao finite row at 164,183 (-45.4 percent); the one-decoy
profile's vacuum option disabled. Telecom unchanged: 28,534 bits, $`1.427 \times 10^{-3}`$ per pulse sent, 20 ms,
eskr 1,070,011. No "Infinity" or "NaN", console clean.


## Round 80: every fibre key a finite key, and the factor of two that was the test's

**On main.** Round 79 (PR #75) merged after its six checks passed, by the user's choice; the demo was
returned to main (2f34c1b, `index-kIMQHozN.js`) and checked live. Two user choices then: the fibre
key as a composable finite key at every fibre site, and its block decided by the published practice.

**Every fibre site, one key.** `run_bb84` and `bb84()` now report as `secure_key_bits` the
composable finite key of a block - Rusca et al.'s 1-decoy bound, or Lim et al.'s for a source that
sends the vacuum - so the use-case pipelines, the two-party demo and its Validations page, the
Python API and the benchmark cannot report different quantities. The per-pulse rate stays asymptotic
and says so; E91 keeps its asymptotic count, labelled.

**The block, decided by the practice: $`10^{7}`$ key-basis detections.** A research pass read the fibre
experiments and deployed systems: they fix the block as a count of key-basis bits, the
privacy-amplification input, and let the time follow from the distance - Rusca et al.'s Table I uses
$`10^{7}`$, Boaron et al. 2018 $`8.2 \times 10^{6}`$ (cut tenfold at 405 km to keep a block under a day), Grunenfelder et
al. 2020 8,149,248, Li et al. 2023 $`10^{8}`$ - while a fixed time is the minority (Lucamarini et al.'s 20
min) and a pulse count mostly a theorist's convention. The default is $`n_Z = 10^{7}`$
(`QKDConfig.finite_key_block*`), with seconds of link time and the run's own pulses offered, and
controls on the page. On the shipped channel the block is 5.3 s at 50 km and 35 s at 100 km and
carries about 5.1 Mbit at either, 0.68 of the asymptotic product. The old $`2 \times 10^{7}`$-pulse block, now an
option, carries 9,811 bits at 50 km and none at 100 km, where two such blocks would.

**Found by checking the default: the factor of two was the test's.** The research's check for the
default was Table I's own block time. Ours came out 2.1 to 2.4 times the paper's at every row: the
detection rate was half the paper's. Rusca et al.'s attenuation is "global" - "the detector and the
internal losses of Bob's apparatus are included" - and this repository's two Table I tests had
applied a 50 percent detector on top of it, 3 dB too much. With it applied once:
- the 1-decoy bound reads 1.03 / 1.04 of Table I at 26 dB (n_Z $`10^{7}`$ / $`10^{9}`$), 0.96 / 0.97 at 46 dB and
  0.80 / 0.84 at 56 dB; under the paper's own dead-time convention (its Eq. B3 sums the Z-basis
  detections, where `dead_time_factor` charges each detector its own clicks) the 26 dB row is
  reproduced to a few parts in a thousand;
- the time to fill a block is within 10 percent (13.4 s against 14 s; 1,240 s against 20 min);
- Lim et al.'s bound reads 0.91 / 0.96 and 0.86 / 0.90 of the 2-decoy rows;
- Round 79's reading of (A16) is confirmed: with the decoy's errors bounding the vacuum the 26 dB
  row reads 1.000, with the signal's 0.868.
The "conservative by 2-3x" that `finite_key.py`, `bb84.py` and the config carried since Round 47, and
Round 79's "within a factor of 2.5" in the README and the report, are corrected; the asserted bands
are tightened to match (1-decoy within 5 percent at 26 and 46 dB, 25 percent at 56 dB; 2-decoy within
20 percent and never above). The 64 dB row is not asserted: the dark counts set it there.

**The asymptotic path, checked at the research's request.** It read our $`1.427 \times 10^{-3}`$ bit per pulse sent
as low for 13 dB. It is the shipped p_Z = p_signal = 0.5: at p_Z = 0.9 the same code gives $`2.34 \times 10^{-3}`$,
and Rusca et al. optimise both. Recorded in the config since Round 47; not a defect.

**The page.** The key-material row names the block and the bound on both use-case pages; the
control plane's channel time is the block's link time on fibre as on the satellite; the Validations
row reads "secure key bits (composable finite key)" with its block, which the two-party payload now
carries from both branches. `qkd_block_s` is emitted to four significant figures at every site: the
satellite's one decimal would print a 20 ms fibre block as 0.0 s, and the rounding gate allows one
rounding per name. `check_qkd.mjs`'s "rate times pulses is bits" identity, true until this round, is
replaced by the block's finite key and the asymptotic product as its ceiling.

**Gates.** `tests/test_the_fibre_key_is_a_finite_key.py` (both languages to the bit over 18 cases,
every caller on one block, the stage's metrics, growth with the block); the rewritten
`tests/test_finite_key_reproduces_the_published_table.py` (the paper's channel, its dead time, its
block times); `tests/test_the_vacuum_decoy_bound_is_lim_2014.py` on the paper's channel. Full suite
and all 18 local gates green.

**Walked locally on a client-only build, then on the deploy (959ce41, `index-BksqMex-.js`), in
Chrome.** Telecom at 50 km: "not yet run" before the run; then 5,184,652 bits, "composable finite key
over a privacy-amplification block of 1e+7 key-basis detections: 5.33e+9 pulses, 5.334 s at the
assumed clock: Rusca et al. 2018 (one decoy), eps_sec 1e-9", the rate unchanged at $`1.427 \times 10^{-3}`$ per pulse
sent, the control plane at 5.3 s of channel time with eskr 1,183,712 and a budget of 3,888,489 bits.
The run's own $`2 \times 10^{7}`$ pulses at 100 km (local build): 0 bits and "A block 2 times larger would carry
one". Validations: "secure key bits (composable finite key) 5,184,652 over a block of 5.33e+9
pulses", the telecom run's count. The satellite unchanged: 91,475 bits over 408.5 s. No "Infinity" or
"NaN", console clean.


## Round 80, continued: the README made a summary, and three defects its screenshots showed

**The user held the merge of #76 until the README was reorganised.** It had grown to 1,200 lines.
The user asked for the development environment, the run steps and the key points in order, Mermaid
diagrams of the architecture and the workflow, the pages' figures, and the long records moved to
split files under `docs/` or into the technical report. Two choices followed: both (the `docs/` files
carry the full text, the report a short appendix pointing to them), and a screenshot of every page.

**The README is a summary: 1,200 lines to 246.** It keeps the summary and the novelty sentence, and
adds an at-a-glance table (what runs, real or simulated, what it is checked against), four Mermaid
diagrams (the architecture, a run's stages, how the QKD key is derived, the development workflow), a
sitemap with the routes, eleven screenshots, the quickstart, the layout and an index of the
documents. The rest moved verbatim, link paths rewritten for the new directory, each file opening
with a note that says so:
- `docs/use-cases.md`: what is and is not new, the positioning, the four workstreams, the use cases.
- `docs/development.md`: the quickstart's notes, the development environment, GPU, FHE, MPC,
  Rust/WASM, the dependency advisories, the languages and the submodules.
- `docs/models-and-benchmarks.md`: the datasets, the benchmark, the model tiers, what the pages show.
- `docs/findings.md`: the WS3 and WS4 challenges, and every concern and recommendation.
- `docs/deployment.md` gains the deployment tiers.
The report gains an appendix that says where each record now lives and states the three findings
that change how its results read.

**What a move does to a gate.** Three tests read the README for a claim that has now moved. Reading
only the README they would have kept passing on a file that no longer holds the claim, so they now
read the moved files too: `test_an_evaluation_sample_says_which_split_it_is`,
`test_a_licence_downgrade_reaches_every_copy` and `test_the_retired_comparisons_stay_retired`. Three
more enumerate with `git ls-files` and could not see a new file until it was staged: document
reachability, the Markdown house style and the AI Act scope. They were run again after `git add`.

**Twelve pointers said "the README" for text that had moved.** Each now names the file that holds
it: three in `docs/findings.md` and one in `docs/development.md` that called the file itself the
README, `publish_hf.py` (twice), `synthetic.py`, two entries in `references/REFERENCES.md`,
`references/satellite-event-count-investigation.md`, `clientSdnController.ts` and an SDN test's
docstring. Two were wrong before the move: `synthetic.py` said the README pointed to Synthea, AMLSim
and MOSTLY-AI, and it never had (Round 17 removed the two submodules); the findings said Al-Kuwari et
al. were "cited elsewhere in this README", and the only other citation is in
`references/REFERENCES.md`. Dated notes that quote an old README line number are history and stay.

**Three defects the screenshots showed, each on the deploy (959ce41, `index-BksqMex-.js`).**
- E2E Orchestration: after a run, six of the ten pipeline nodes were not drawn. React Flow v12 keeps
  a node hidden until it has measured it. Each node now has an explicit width and height ($`190 \times 100`$),
  which it draws without measuring.
- Satellite: the QSDC "not available" label was one line of 199 characters on the live run, wider
  than the diagram: it ran from -107 to 891 in a drawing 780 units wide. It now wraps at its
  separators, at most 110 characters a line, three lines on the default link.
- The live event log, on every page that runs the pipeline: the event type was its label's class, so
  a "log" event's label took `.log`, the log container's own rule. Measured live: 14 such labels,
  each a 44 px box with 12 px padding, a border and the log's background, painted over the line above.
  The class is now `ev-` plus the type. Measured after the fix: 22 "log" labels with no padding,
  border or background, one line (17.5 px) tall, and the stage and metric colours unchanged.
The screenshots were taken again after the fixes and each was opened and read.

**The new summary text, checked against the code.** The at-a-glance table claimed NIST's ACVP cases
for the PQC row as a whole; the cases are ML-KEM-768's only, and the row now says so. It called the
fibre key "a composable finite key" for BB84 and E91; E91's is the asymptotic count, secure fraction
times sifted bits, and the row now says so. Confirmed as written: eleven published models, each at a
pinned revision and each runnable in the browser; Liao's pass within 1 percent (detections -0.9
percent); 23 Micius nights; the QML detector's logistic-regression baseline on the same split; MCP
results signed with ML-DSA-65; the three CI jobs; the Quickstart's files, port and arguments.

**A count in this round's own log was wrong.** The log said seven rounds had recorded the Table I
factor as this code's conservatism, and the report appendix's first draft took the number from it.
The test that applied the detector twice was written in Round 47 (3c63ea8: `detector_efficiency`
0.5 on the stated total attenuation), thirty-three rounds before. Both are corrected, and the
appendix states the error-correction efficiency its Khmelev ratio needs: 0.56 at 1.16, 0.51 at their
own 1.44.

**The diagrams, measured at the width GitHub gives them.** GitHub scales a Mermaid diagram to its
column, about 830 px beside the repository sidebar. Rendered with Mermaid 12.1.0 and measured, the
first drafts of three were 1,795, 1,512 and 1,163 px wide, so the architecture would have shown at
half size, about 7 px text. Each was laid out again (the browser's six parts as a grid, the run's
stages in three steps, the workflow in two rows) and all five now draw at full size, 456 to 744 px.
The workflow had also drawn the merge before the deploy; each branch is deployed and walked before
it merges, and main again after, and it now says so. A dotted arrow drawn through a box's title,
and an edge wrapped through it, were removed.

**The report's build note named the other engine.** Its first line and its Reproduction note said
`xelatex`; its preamble says the toolchain is pinned to `pdflatex` because `xelatex` once fell back
to nullfont, and `make report` runs `pdflatex`. Both engines build the same sixteen pages today,
with the same fonts and images, so nothing was broken; both notes now name `make report`.

**Gates.** All 18 local gates, the full suite among them (937 passed, 7 skipped), on the tree
before the diagrams were laid out again; the document gates again after it; `tsc`, the JSX-spaces
check and a client-only build.

**CI green on 8773af6 (six checks), then deployed from git and walked in Chrome
(`index-CO2HFevZ.js`, replacing `index-BksqMex-.js`).** Measured on the live pages, the same way the
three defects were measured before the fix:
- E2E Orchestration after a finance run reached "done": ten nodes, all drawn, each $`190 \times 100`$; none
  hidden. The event log's 22 "log" labels have no padding, border or background and are one line
  (18 px); no span carries the class `log`.
- Satellite: the QSDC label is three lines (40, 98 and 55 characters) from 154 to 630 in the
  780-unit drawing, where it had been one line from -107 to 891. The key is 91,475 bits, unchanged;
  the Network tab opens on "One pass over one station".
- Telecom: 5,184,652 bits over a block of 5,334,030,000 pulses, unchanged; Validations reads the same
  count over $`5.33 \times 10^{9}`$ pulses.
- Finance and medical runs end "done" and PASS with plain log labels; the Overview, Value (the
  novelty sentence intact), Use cases and Genomics pages render. No page shows `NaN`, `undefined`,
  `Infinity` or `[object Object]`, and the console showed no error through a fresh load and a run.
On GitHub the branch's README draws all five diagrams at full size in an 846 px column and loads
all eleven screenshots.


## Round 80, continued: the diagrams during a run, the report's figures, and two pipelines brought into step

**The user held the merge again.** The technical report had no architecture diagram of the
verification environment or of the implementation workflow; neither the README nor the report had a
flowchart of each use case's implementation; and during a run the E2E simulation diagrams on every
tab showed text that could not be read, overlapped, or ran out of its box. The user pointed to the
canvas of the PQC-QKD demo's /e2e page and asked for the sidebar to collapse if that was advisable.
Choices: the orchestration graph readable now and a grouped canvas as a follow-up round; the run
status in the sidebar; a sidebar that collapses, remembers, and starts collapsed on narrow windows;
TikZ in the report and Mermaid in the README, held together by a test; the use-case flowcharts
collapsible in the README, naming what implements each stage, in a new report section before the
results.

**Measured on the deploy (8773af6, Chrome, $`1280 \times 677`$) before the fixes.**
- E2E Orchestration: ten stages in one row at 0.36 scale, captions about 4.7 px. And no edges at all:
  0 of 9 at load, during a run and after it. Round 80's explicit node size kept the nodes drawn, but
  a node object rebuilt without `measured` loses its handle positions in React Flow 12, and a node of
  fixed size is never measured again, so every edge went. The nodes now carry `measured`.
- Every use-case page, during a run: steps not yet run drawn at 0.26 opacity, about 1.9 : 1 against
  the panel; a status chip fixed to the corner, over the diagram's lower rows, its legend and the
  Metrics table; labels in boxes and bars never wrapped, the comparison bar's label edge to edge; the
  telecom header's subtitle at the edge of its box.
- Validations (from the README's screenshot): the BB84 chart's rotated "secure bits" axis title drawn
  over its seven-digit tick labels.

**The fixes, measured again in the browser.**
- The graph wraps into rows chosen from its frame's width: two rows of five at 0.88 scale with the
  sidebar open at 1280 px, full scale with it collapsed, rows of four at 1024 px. Stages are numbered,
  edges carry arrowheads, a row ends in a wrap edge to the next, the zoom controls sit in a strip of
  their own, and the page scrolls under the wheel. Nine edges at load, two seconds into a run and
  after "done".
- The two-party diagrams wrap every label by its width measured with the page's own font, in arrows,
  boxes and bars, and a row grows by the lines its label needs; room for the step's mark is kept so a
  tick arriving cannot re-wrap a row. Steps not yet run are drawn at 0.6, about 4.5 : 1. The party
  headers are 236 units wide, with subtitles that wrap.
- The run status moved into the sidebar, a live region always present, every in-flight state shown;
  no fixed-position element remains at 901 px and above. On a phone the sidebar is a top bar that
  scrolls away, so there the status box floats as the chip did.
- The sidebar collapses to a 64 px rail of short labels (full names as accessible names and
  tooltips), remembers the choice per browser, and starts collapsed from 901 to 1099 px.
- The secure-bits axis prints compact ticks (4.5M).

**The report and the README.** A new report section, "Implementation and verification architecture",
holds seven TikZ figures: the verification environment, the implementation workflow, and the five
use-case flowcharts. The README carries the same seven in Mermaid, the use cases and the environment
in click-to-open sections; `tests/test_the_report_figures_match_the_readme.py` pairs them by a
`figure:` key and requires the same labels in both. Each Mermaid diagram was rendered and measured
first: all fit GitHub's README column at full size.

**A survey of both pipelines for the flowcharts found what the pages did not say.** Checked in the
code before anything was drawn:
- The browser's genomics secure sum added `floor(u() * 100)` per party, stand-ins, while the page and
  its diagram said the cohorts pool allele counts. By the user's choice it now pools the real counts:
  the backend's four cohorts, split as the backend splits them, at PGS000004's first variant
  (1:100880328:T) over the 30 bundled 1000 Genomes individuals: 23, over Z_29, equal to the plain
  total. The seeded stream is consumed as before, so everything downstream is unchanged (PRS -0.2332,
  class 0), and the log names the pooled count only, never a cohort's.
- The full deployment ignored two settings the page offers, and by the user's choice both were fixed
  in this round: the E91 protocol, which reached only OptiQKD, so both QKD stages ran BB84 whatever
  was selected; and the PQC-only profile on satellite, under which the free-space QKD and QSDC stages
  ran anyway, and under which OptiQKD tuned a disabled channel everywhere. Python now runs E91 on both
  stages (an asymptotic key, mixed at 256 bits or more), and skips QKD, QSDC and OptiQKD under PQC-only.
  `tests/test_the_full_deployment_runs_the_selected_protocol.py`, including the browser's E91 against
  Python's on the same channel: the same CHSH S and expected QBER, the key within 3 percent.
- The README's new QKD-key diagram said a key of 256 bits or more is folded into the session key.
  Only the full deployment does that; the browser reports the key length and derives no key material,
  by design. The diagram now branches on where the run executes.
- Recorded, not changed: the browser logs a failed stage and continues where Python stops the run;
  Python's QSDC test is a finite-sample bound where the browser's is asymptotic; Python's E91 also
  aborts above a QBER of 0.11, which changes no outcome because the secure fraction is zero above
  about 0.10. Two comments still described the 16- and 12-row federated samples of an earlier round;
  they are 400 rows now, and the comments say so.

**The report's satellite sentence** said the same gap on two passes "is the analysis and not the
channel". It is an inference the next round's Chernoff-type bound exists to test; it now says the gap
points to the analysis, as the appendix does.

**Gates.** All 18 local gates on the final tree, the full suite among them; tsc, the JSX-spaces
check and the web node checks; the new figure and protocol tests.

**CI green on eed888b (six checks), then deployed from git and walked in Chrome at $`1280 \times 677`$
(`index-DLwSRnva.js`).**
- E2E Orchestration: two rows of five at 0.88 scale, nine edges at load, two seconds into a run and
  after "done". In a tab Chrome had not yet shown, the first measurement read no edges and the default
  scale - rendering is suspended there - and the graph drew both as soon as the tab was shown.
- The sidebar collapses to a 64 px rail (links keep their full names), stays collapsed on the next
  page, and the graph then draws at full scale with all nine edges. The choice was removed from the
  browser afterwards. The only fixed-position elements on the page were the browser extension's own.
- Genomics: "secure sum of allele counts over GF(29), pooled = 23", four cohorts, PRS -0.2332, class 0.
- Telecom mid-run: the running step at 1, finished steps at 0.95, pending ones at 0.6; the sidebar
  said "running, stage qml_ids"; the run ended at 5,184,652 bits. Validations: the secure-bits axis
  reads 1.5M to 6M, and the same count.
- Satellite: 91,475 bits; the QSDC label three lines, 154 to 630 of 780. No page showed `NaN`,
  `undefined`, `Infinity` or `[object Object]`, and the console showed no error.
On GitHub the branch's README opens each collapsed section to its diagram: the five use cases and the
verification environment, each rendered at the column's width.


## Round 80, continued: the report's figures and tables laid out, and a scan of every page's text

**The user held the merge a third time.** In the technical report, Figure 1's graphs had text over
their lines, and in Figure 2 `scripts/ci_local.sh:` ran to the edge of its box. The user asked for both
to be fixed, for every other figure and table in the pages and documents to be checked for the same,
and for the re-check to become a checklist row or a gate.

**What looking further found in the report.** The committed PDF (3eba542), rebuilt to read its log,
carried nine "Overfull \hbox" warnings, each a line set wider than its box. Nothing read the log.
- The models table, 393 pt wider than the text: its Dataset column printed off the page.
- The scope box, 209 pt: the rule and the paragraph after it set as one line.
- The licences table, 40 pt: `BTS1_BTS2_fields_preserved.csv` over the next column.
- 28 pt in `quantum_beats_classical: false`; 3 pt in Figure 2's `scripts/ci_local.sh` box, the one
  the user saw; four more of 1 to 20 pt in the abstract, the appendix's file list and the
  reproduction note.

The baselines figure also showed numbers from 13 August. Nothing ran `report/build_figures.py` but a
hand, and the figure drew the satellite forecaster at 0.45 where `models/metrics.json` has said 0.0
since.

**The fixes in the report.**
- Figure 1, right: the three labels moved off the curve and out from under the title, each on a
  leader line. Left: "max margin" above its point on a leader, the legend lower left.
- Figure 2: the box is 36 mm, with room either side of its label. The figure now also names the gates
  added below.
- The baselines figure is redrawn from the current metrics. Its labels are two lines (the use case,
  then the model), and a measured zero is printed where its bar would be.
- Tables and text:
  - The models table runs at full width, its keys and file names breakable at "." and "_".
  - The licences and findings tables use ragged-right columns.
  - Underscores are breakable in running text.
  - A blank line now precedes the scope box's rule.
- The build now logs no overfull warnings.

**Gates for the report.**
- `report/build_figures.py` checks every figure before writing it, on the renderer. It looks for any
  two pieces of text that overlap: titles, axis labels, the tick labels drawn, annotations and legend
  entries. It also looks for any drawn line through a label, the title or the legend. It refuses to
  write a figure with a finding, and `make report` runs it.
- `make report` fails on any "Overfull \hbox" in the LaTeX log.
- `tests/test_the_report_is_laid_out_without_overlaps.py` checks three things:
  - the figures pass the check;
  - the check catches Figure 1's right panel exactly as published: a label under the title and two
    on the curve;
  - the Makefile keeps both gates.

  CI has no LaTeX, so the overfull half runs locally, and the test holds the Makefile to it.
- The staleness gate counts `models/metrics.json` and the registry as inputs of the PDF, so a figure
  drawn from old metrics fails it.

**The same look over the pages: a scan.** `web/scripts/check_text_overlap.mjs` drives a headless
Chrome over eleven views. It runs each page's pipeline and scrolls through so that lazily drawn charts
render. Then it measures:
- text over text in every SVG, rotated labels by their true outline;
- text past its SVG on any edge;
- text out of the box it labels, or into a dot drawn in that box;
- pipeline-graph text out of its node.

Its first run found four faults, none seen before:
- Validations, network panel: "ML-KEM-768 (RFC 9370) + PPK (RFC 8784)" ran out of its box. It now
  reads "ML-KEM-768 + PPK (RFC 9370, 8784)".
- Validations, MPC benchmark: "2200 ms" wrapped onto two lines, and the top tick was cut off above the
  chart.
- The real-data scatter on the use-case pages:
  - Recharts anchors a rotated y title at its start, so titles ran out of the top of the 230 px charts
    (" (log)" was cut);
  - "10000" ran under the title.

  The titles are now centred on their axes, and the log ticks are compact (1k, 10k).
- The per-class F1 chart: "photon_number_splitting", drawn at -25 degrees, ran below the chart and
  lost its first letter. The chart now uses horizontal bars, with the names level down the side.

**In another font, three more.** The pages use the visitor's `system-ui`. On this workstation that
resolves to Noto Sans. GitHub's Ubuntu runners, and many Linux desktops, resolve it to DejaVu Sans,
about a tenth wider. Under DejaVu the scan found three more faults:
- the Overview diagram's "bundled sample rows" ran out of its box;
- two titles there, "QKD link (BB84 decoy / E91)" and "Federated training", ran into their badge dots;
- the MPC ticks wrapped again at the 66 px the first fix had given them.

The scan had no rule for text over a dot until then. The boxes are now widened with room for DejaVu.
The MPC ticks are plain numbers, with the unit in the line above each chart, so their width no longer
depends on the font.

**Two more rules, and what they found.** The regenerated Overview screenshot showed "count only - not
mixed in" against the QKD box's border. The scan compared a label only with the box it sits in, and
this label sits in none: it touched the border by 1 px here, and crossed it by about ten in DejaVu.
- **Label clearance.** A label now keeps 2 px clear of any stroked box it is not inside. The QKD box
  moved 30 units right.
- **Wide HTML.** The scan had measured SVG text only. It now also flags:
  - on a desktop, a box that scrolls sideways by 16 px or less, which is a margin or a word that
    will not break, not content;
  - content wider than a box that does not scroll;
  - a page that scrolls sideways.

  Some scrolling is by design and is not reported. On a phone every table and wide diagram scrolls
  in its own box. A data table of seven or more columns scrolls on a desktop too, once the window is
  narrower than it. A first version that reported those flagged six tables at 390 px for scrolling
  4 to 15 px, and would have made the gate depend on how many digits a number has.

The HTML rules found the Metrics card scrolling sideways by 3 to 5 px after a run, on up to five
pages; the widths depend on the run's values. The longest metric names, such as
"encrypted_tier_within_operational_window", are 268 px of unbroken text. Names now break after each
underscore, using `<wbr>` so a copied name is unchanged; values break anywhere. The two sliders' default 2 px side margins, which pushed them into their cards' padding,
are removed once in CSS for every slider. The benchmark's eleven-column table, 5 px too wide for its
card at 1280 px in DejaVu, has narrower cells.

**The clearance rule's first version matched no box.** It read the stroke width as `+"1.6px"`, which
is NaN. Run first on the label that prompted it, it found nothing, and that is how the bug showed.

**Scanning with the network cut found a false statement.** CI is offline by design, so the CI scan
lets the page reach localhost only. The published models' evaluation samples come from the Hugging
Face Hub, so their stage fails there, and the rest of the run goes on. Probing that run, the finance
page logged that `finance_aml.gbm` "is published and pinned but ships no eval_sample.json at that
revision", and the verification logged "no published evaluation sample". The sample is published.
The fetch returned `null` for a 404 and for every failure alike (offline, a timeout, an outage, a
rate limit), and the page read `null` as the Hub's answer. The `null` was cached, so a visitor whose
first request timed out was told the same for the rest of the session.

Now only a 404 reads as "no sample", and only the Hub's answers are cached. A failed request is
reported as one, with its reason and the sentence "This says nothing about whether the model
publishes one", and the next run asks again. `web/scripts/check_sample_fetch.mjs` replaces `fetch`
with each kind of failure, through the real module, and checks both readers. It runs from
`tests/test_a_failed_fetch_is_not_an_absent_sample.py`, so CI runs it. Seeded, the module before the
fix fails it on all four kinds.

**Gates for the pages.** After the fixes the scan passes in both fonts at three sizes: $`1280 \times 720`$,
$`1024 \times 700`$ and $`390 \times 800`$. It runs in three places:
- `scripts/ci_local.sh` step 8, on a client-only build, in the local font;
- the CI web job, on the runner, in DejaVu Sans, offline (`SCAN_OFFLINE=1`: localhost only);
- `npm run check:text-layout`.

It was seeded on the builds before each fix:
- under DejaVu, it reports that build's five findings, the two dots among them;
- with the later rules, it reports the label, and the Metrics card on five pages.

**The README's diagrams, measured the same way.** `web/scripts/check_readme_mermaid.mjs` renders every
Mermaid block with Mermaid 12 in a headless Chrome and measures it. It finds a label out of its node
(a decision by its diamond, not its bounding box), a label over another, an edge label over a node,
and an edge through a node's text. All eleven README diagrams pass.

It was seeded both ways:
- shapes shrunk to 70 percent gave 99 findings;
- diamonds narrowed by their points gave findings of the diamond rule, with the text still inside
  each bounding box.

Mermaid is not a dependency of this project, so its bundle is passed in. This check is a checklist
row, not a CI gate.

Figure 2's README twin names the new gates, as the report's figure does, and the label test holds the
two equal. The eleven screenshots were regenerated from this tree.

The local gates' first run on this tree failed one test. The dead-component gate read the new
axis-title helper, a capitalised inner function passed to Recharts and never written as a tag, as a
component nobody renders. It is now an anonymous render function, with the same output.

**CI green on effe07d (eight checks), then deployed from git and walked (`index-DtxjSoAc.js`).**
- **CI.** The web job ran the scan on the runner, offline: all eleven views passed. The Python job
  ran the two new tests.
- **The scan against the deploy.** No findings in the local font (Noto Sans CJK JP) at 1280 and
  390 px, nor in DejaVu Sans at 1280 px. The scan now prints the font it measured, so "the runner's
  font" is read from a run rather than assumed.
- **Overview and Validations, in the user's Chrome** ($`1280 \times 677`$; `system-ui` as wide as Noto Sans
  CJK JP). The scan's own measurement, run in the page after each page's run, found nothing on
  either page.
  - Overview: "count only - not mixed in" clears the QKD box by 27 px.
  - Validations: the MPC charts read "median time in ms" with ticks from 0 to 2200, and the IPsec
    lane reads "ML-KEM-768 + PPK (RFC 9370, 8784)". The secure-bits axis reads 1.5M to 6M.
- **Finance.** The run ended done, PASS. The Metrics and Detailed results cards do not scroll, and
  both published models were re-scored with verification PASS.
- **A failed sample fetch, on the deploy.** With requests to the Hub refused in the page, the log
  said the sample "could not be fetched", gave the reason, and said this is no evidence that the
  model publishes none. There was no "ships no eval_sample.json". With the network restored, the
  next run fetched the sample and both verifications passed, so the failure was not cached.
- **Telecom.** The run ended done, PASS, with every per-class name whole, "photon_number_splitting"
  among them.
- **Overall.** No page scrolled sideways, and the console showed no errors. The tab was closed, and
  no sidebar preference was stored.


## Round 80, continued: the use-case pages drawn as their architecture, animated by the run

**The user held the merge a fourth time.** The E2E page's graph was confirmed. The user asked for the
same kind of animation on the five use-case pages, where it was hard to see how a stage moves inside
each party, and which way its arrows go. The user also chose to make the README diagram check a CI
gate. Choices:
- **Layout:** swimlanes. Each party is a column of components, with a lane per stage between them.
- **The sequence diagram:** replaced, its labels moved to the canvas and a stage list.
- **Parties:** the run's real ones.
- **Animation:** flowing dashes, as on the E2E graph, plus a token travelling the way the data goes.

**What was built** (`web/src/components/UseCaseCanvas.tsx`, on React Flow like the E2E graph):
- **Running stage:** its components glow, its lane's dashes flow, and a token travels the way the
  data goes, both ways for an exchange.
- **Finished stage:** marked done. One whose run failed, such as a key agreement left with no key
  bits, is marked failed in red.
- **Status line:** names every row that runs: private inference is the FHE lane, the MPC lane and the
  published model at once.
- **Stage list under the canvas:** each stage's full label with the run's values. These are the
  sequence diagram's labels, unchanged, in `web/src/lib/useCaseFlows.ts`. Every rule they carry
  survives: the observed inference backend, the three QSDC states, the eavesdropper read from the
  run, and the quantum lane dropped under PQC-only.
- **The session key:** runs down a bus from the handshake to its two consumers in the code, the PSI's
  HMAC key and the seed of the federated masks.
- **Many-party stages:** every party the run has, from its own counts (`qfl_clients`,
  `qsms_parties`) or else the configuration's: four hospitals, four federated clients, four cohorts.
- **Eve:** drawn on the quantum lane when the run sets her, with the fraction it reports.
- **Reduced motion:** with prefers-reduced-motion there are no tokens, the dashes stand still and the
  glow does not pulse. Measured in a run: eight tokens and moving dashes against none.
- **Exports:** the PNG and the GIF export the canvas. Both were downloaded from a run, the PNG was
  opened, and no error was logged.

**Drawing where each stage runs found three facts the old figure had wrong:**
- **Satellite direction.** The satellite's key and its QSDC telemetry were drawn ground to satellite,
  and the ground station was labelled "telemetry uplink". The code models a downlink (Liao et al.
  2017's Micius), satellite to ground, for both. They are now drawn down the link.
- **Party counts.** Genomics drew two cohorts for a secure sum the run makes over four, and medical
  drew one hospital for four.
- **PQC-only satellite.** Under a PQC-only profile on satellite, both figures drew a quantum QSDC
  arrow with an em-dash secrecy. The browser skips QSDC there and sends the telemetry under the PQC
  session key: the channel the run had said did not exist, a defect class fixed in both pipelines
  earlier this round. The lane is now classical, and its label says QSDC was skipped.

**Building the canvas found four faults of its own, each measured before it was fixed:**
- **Hidden arrowheads.** Every lane began and ended 11 units inside its boxes, which hid the
  arrowheads. A timing fault was suspected first; measuring showed a global `.react-flow__node`
  rule, written for the E2E graph, padding every node by 12 plus a border.
- **Marker colours.** SVG markers take their colour as an attribute, where `var()` does not resolve,
  so the arrowheads drew as bars.
- **Crossing lanes.** Parties drawn two to a line would route one lane through its neighbour.
- **Badges.** The status badges sat on the box borders, half outside, which the scan reports as text
  out of its node. They now sit inside.

**Gates.**
- `web/scripts/check_use_case_canvas.mjs` runs from `tests/test_the_use_case_canvas_draws_what_runs.py`
  in the Python suite, which CI runs. It checks:
  - every stage has a home on the canvas;
  - the satellite's key and telemetry come down the link;
  - the parties are the run's;
  - the inference client is the side whose input it protects (Bank B on finance);
  - no quantum lane appears under PQC-only.

  Seeded with the old drawing's uplink, it fails.
- The text-layout scan gained a rule for edge labels: a label must not lie over a node or another
  label. Seeded by moving a lane label onto a box in the page, it reports both.
- **The README's diagrams are a CI gate, at the owner's choice.** Mermaid 12.2.0 is a dev dependency
  for this check alone, and the app never imports it; `npm audit` reports 0 vulnerabilities. The
  web job and `scripts/ci_local.sh` step 8 run `npm run check:readme-mermaid`.

  The check also gained the width rule it had printed and never enforced: every diagram must fit
  GitHub's 830 px column. Seeded at 600 px, it reports the four wider diagrams. All eleven pass.

**CI green on a8a6daf (eight checks), then deployed from git and walked (`index-CN1DlNlf.js`, the
same bundle the local build produced).**
- **CI.** On the runner, offline and in DejaVu Sans, the scan passed on all eleven views with the
  canvas on all five pages. The README diagram gate passed on all eleven diagrams, each within 830 px.
- **In the user's Chrome** ($`1280 \times 677`$), every use case was run, and the scan's measurement run in
  the page found nothing:

  | Use case | Stages | Parties drawn | Session-key bus |
  |---|---|---|---|
  | finance | 9 of 9 done | four clients | 4 edges (PSI and federated, both sides) |
  | medical | 8 of 8 done | four hospitals | 2 edges |
  | genomics | 8 of 8 done | four cohorts | none (no consumer) |
  | telecom | 6 of 6 done | the two sites | none |
  | satellite | done | the two sites | none |

  - Mid-run on finance, the private-inference rows glowed with their lanes flowing, and the sidebar
    read "running private_inference".
  - On satellite, both quantum lanes carry their arrowhead at the ground station alone: downlinks.
    The QSDC row's two boxes were marked failed, link-budget limited.
  - The console showed no error, no page printed `NaN` or `undefined`, the tab was closed, and no
    sidebar preference was stored.
- **Exports from the deploy.** A headless run of the deployed medical page exported its PNG and its
  GIF. The GIF's nine frames step from idle through the running private inference to 7 of 8 done.
- **The scan against the deploy:** no findings in the local font at 1280 and 390 px, nor in DejaVu
  Sans at 1280 px.


## Round 80, continued: the README's screenshots taken again, and what looking at them found

**The user held the merge a fifth time.** The user asked for the screenshots of each SPA page in the
README to be re-taken after checking the pages work, and for any bugs the captures show to be
reported and fixed. The user also chose the next round: the architecture canvas on the E2E page.

**Why the images may have looked stale.** The branch served all eleven images byte for byte as
committed: each `raw.githubusercontent.com` copy was compared with the local file by SHA-256. On
`main` none of them exists. The README with screenshots arrives with this pull request, so the
repository's front page shows no screenshots until it merges.

**What looking at each capture found, all fixed:**
- **E2E Orchestration.** The graph's zoom controls drew as near-white squares with near-invisible
  icons: React Flow's default light theme on the dark panel. The graph's connection handles showed
  as dots on every node. The controls are themed, and the handles are not drawn on any graph; their
  positions still anchor the edges.
- **Satellite, Network tab.** The pass chart's time axis read -214, -198 ... -102, -90 ... -6, 1, 9:
  steps of 16, then 12, then 8. It was a category axis over samples not evenly spaced in time. It is
  now numeric, with ticks at a round step (-180 to 180 by 60 on Liao's pass).
- **Introduction and Value.** The regulatory clock's dashed "today" line ran through six dated
  labels: "FIPS 140-2 historical", "agency plans due", "FAR rule proposed", "new NSS acquisitions",
  "AI Act Art. 50" and "EU first steps". This is the class of fault the user found in the report's
  Figure 1, and no rule compared text with a line.
  - The labels now carry a halo: their outline painted first, in the panel's colour.
  - A four-unit halo masked the line under the letters but still showed it in the space between two
    words, so the halo is six units.
  - The markers are drawn after the labels, so a halo cannot clip one.
- **Validations.** The capture clicked two of the page's four runs, so the README showed the ML-DSA
  and handshake cards empty. It now runs all four.
- **Medical canvas wording.** The CKKS evaluator said "evaluates the linear layer" while medical
  runs an encrypted CNN, convolution and dense layers. It now says "linear layers", which is true of
  both.

**A new rule in the scan: text with a line through it.**
- Every drawn line, path and polyline is sampled against every label, except a chart's own grid,
  axes and legend.
- Only what is drawn counts. A curve clipped to its plot area by a clip-path is sampled inside the
  clip alone; the first version reported the QSDC chart's tick "500" under a curve that is never
  drawn there.
- A label with a halo at least half its font size wide is not reported.
- Seeded on the build before the fix, it reports the six clock labels. On the four-unit halo it
  reports them again; a first version that accepted any halo of 2 units had passed that build while
  the line still showed between words.

**CI green on fe87591 (eight checks), then deployed (`index-BvQcfVom.js`, the bundle the local build
produced) and walked in the user's Chrome.**
- **The clock.** Its labels carry the six-unit halo in the panel's colour, the markers are drawn
  above them, and the line rule, run in the page, finds nothing.
- **Validations:** all four cards show their results.
- **The E2E graph:** dark zoom controls with light icons, and no connection dots.
- **The pass chart:** its time axis reads -180 to 180 by 60.
- **Overall:** the console was clean, the tab was closed, and no sidebar preference was stored.

**The README's eleven screenshots were then taken from the deploy and read one by one, with no
further fault.** The overview and use-cases images came out byte-identical to the last capture,
their pages unchanged.


## Round 81: the E2E page drawn as its architecture, and a canvas that said more than it drew

**Round 80 closed on `main` first.** The user approved the merge once CI was green on 16b3ea8.
- **Merge.** Eight checks were green; PR #76 merged as 2fc7d92, a merge commit like those before it.
  Its tree is identical to 16b3ea8's.
- **Deploy.** `deploy_demo.sh --return-to-main` put the box on `main` at 2fc7d92, serving
  `index-BvQcfVom.js`, the bundle that was walked before the merge, and the public URL answered 200.
- **Walked in the user's Chrome**, in a fresh tab with the bundle hash checked.
  - All five use-case canvases ran to "done". The satellite's QSDC stage reports "not available,
    link-budget limited", which is the run's own verdict at 32.2 dB.
  - The Network tab's pass chart reads -180 to 180 by 60.
  - The clock's labels carry their halo.
  - Validations ran all four cards.
  - The E2E page ran to "done".
  - The console was clean, the tab was closed, and no sidebar preference was stored.
- **The README on `main` shows its screenshots.** All eleven images served for `main` match the
  committed files by SHA-256, and GitHub's rendered README loaded all eleven at $`1366 \times 1500`$.
- **The page scan, against the live site.** In the local font and in the CI runner's DejaVu Sans,
  at $`1280 \times 720`$, eleven views passed.

**The user's choices for this round.** Tabs: "Architecture" and "Stage order" on the E2E page. The
generic demo drawn between Party A and Party B.

**What the walk found: the canvas said more than it drew.** On telecom and satellite:
- The legend listed CKKS ciphertext, MPC shares and the session-key bus, though neither canvas
  draws any of them.
- The caption described an MPC-FHE inference ("linear layers under CKKS, the non-linear argmax as
  MPC") that neither run performs.
- On satellite, the caption put the satellite and its ground station "over a WAN".
- Under a PQC-only profile, every caption still said "the quantum channel is simulated".

One legend and one caption had served all five use cases. Both are now built from the rows the
canvas draws, in `src/lib/useCaseFlows.ts`:
- `drawnChannels` gives the lanes drawn, and gives the key bus exactly where a stage reads the
  session key. Only the keyed-hash PSI and the federated masks read `_sessionKey` in
  `clientCompute`.
- `captionOf` writes each spec's own sentence on how the parties meet, adds the MPC-FHE sentence
  only where a private inference runs, and says when a profile has no quantum channel.
- Genomics' legend loses the key bus as a result. Its secure sum does not read the session key, and
  the canvas never drew one there.

**The E2E page.**
- **The tabs.** The canvas of the use-case pages is shown in an Architecture tab, for the selected
  use case. The stage-order graph is kept in a Stage order tab: it is the one figure that also
  places the stages only the full deployment runs (Explainability, OptiQKD, Telemetry anomaly).
- **The generic demo.** It has a spec: Party A holds a list and the input, and Party B holds a list
  and the model. Its stages are `clientCompute`'s `demo` flow: a keyed-hash PSI, then the MPC-FHE
  inference on synthetic features. `/usecase/demo` stays an unknown page, because a page needs a
  page entry as well as a spec.
- **The exports follow the view on show.** The PNG button names the figure it saves
  (`<usecase>-architecture.png` or `<usecase>-stage-order.png`). The GIF recorder looks up its node
  at each frame, since only the shown tab is in the document. Frames of different heights are
  padded to the largest.
- **One config for both canvases.** The use-case page and the E2E page draw from the same
  config object, `diagramConfig` in `usePipelineRun`.

**Gates.**
- **`check:use-case-canvas` now covers six canvases and three more facts:**
  - the legend lists only the lanes drawn;
  - the caption claims only what the run does;
  - every entry in the E2E selector has a canvas.
- **Seeded four ways, each read red with its own message:**
  - the MPC-FHE sentence on every caption;
  - a legend of all five lanes;
  - the satellite back on a WAN;
  - the demo's spec removed.
- **The Python suite pins the first seed:** `test_the_check_fails_on_the_one_caption_for_all`.
- **The page scan covers thirteen views**, adding the E2E page's Stage order tab and the demo's
  canvas. They pass on a local client-only build in both fonts at $`1280 \times 720`$, and at $`390 \times 844`$ and
  $`768 \times 1024`$.
- **The GIF export after a mid-run switch to Stage order and back** encodes to a GIF89a of
  $`1417 \times 1864`$ (checked in the page, without downloading anything).

**CI green on fdee674 (six checks), then deployed (`index-aqLCns1S.js`, the bundle the local
client-only build produced) and walked in the user's Chrome.**
- **The E2E page.** It opens on the Architecture tab, with a "Two views of the run" key point and an
  "Architecture (PNG, hi-DPI)" button. A finance run reached 9 of 9 stages. Switched to Stage order
  mid-run, the graph showed the stage then running, and the canvas carried on after switching back.
- **The demo.** `?usecase=demo` drew Party A and Party B with their roles and ran 8 of 8 stages, none
  failed, with the five-entry legend its PSI earns.
- **Telecom and satellite.** Each legend reads "classical" and "quantum", with captions of their own.
  Satellite under PQC-only reads "classical" alone and says the profile has no quantum channel.
- **Genomics.** The legend carries four entries, with no key bus.
- **Storage.** Nothing was stored: local storage was empty, and the key source was back to its
  default after a reload.
- **Console and tab.** The console was clean on every page, and the tab was closed.
- **The page scan against the deploy.** All thirteen views passed in both fonts at $`1280 \times 720`$.

**The README's screenshots were taken from the deploy after the walk, and read.**
- **Changed by this round, committed:** the E2E page, now on its Architecture tab, and the
  genomics, telecom and satellite pages, whose legends and captions changed.
- **Left as they were:**
  - finance, medical and validations, which differ only in measured timings;
  - four pages that came out byte-identical.


## Round 82: the finite key's statistics, and a third error in the one-decoy bound

**Round 81 closed on `main` first.**
- **Merge.** CI was green on 72f5bea (six checks), and the user approved merging after CI. PR #77
  merged as 7f82ae3, a merge commit whose tree is identical to 72f5bea's.
- **Deploy.** `deploy_demo.sh --return-to-main` put the box on `main` at 7f82ae3, serving
  `index-aqLCns1S.js`, the bundle walked on the branch.
- **Walked in the user's Chrome.** The E2E tabs ran to 9 of 9, and the satellite legend and caption
  read as on the branch. The console was clean, nothing was stored, and the tab was closed.
- **The README on `main`** serves its eleven screenshots byte for byte.

**The question this round tested.** Round 79 found the model's satellite key 0.55 of Liao et al.
2017's published key on the same pass and 0.56 of Khmelev et al. 2023's on theirs. It read the same
fraction twice as the gap being the analysis: Hoeffding statistics here, Chernoff bounds there. The
user chose to test that.

**The papers, read on the rendered pages.**
- **Khmelev et al.** cite Zhang, Zhao, Razavi and Ma, Phys. Rev. A 95, 012333 (2017), for their
  Chernoff bounds.
- **Yin, Zhou, Gu, Xie, Lu and Chen, Sci. Rep. 10, 14312 (2020)**, give closed forms for the
  expectation of a sum of independent Bernoulli variables from its observed value, with
  $`\beta = \ln(1/\varepsilon)`$:
  - Eq. (9): `x + beta + sqrt(2 beta x + beta^2)`;
  - Eq. (10): `x - beta/2 - sqrt(2 beta x + beta^2/4)`.
- **Yin et al. on Zhang et al.** They call Zhang et al.'s inverse solution not rigorous, because it
  puts the observed value where the bound needs the expectation. On these passes the two differ by
  under 0.3 percent of the key.

**What was measured, and what it found.**
- **Neither statistics is tighter everywhere.** Chernoff's deviation, about $`\sqrt{2\beta x}`$, beats
  Hoeffding's $`\sqrt{n\beta/2}`$ on the basis total only for a count under a quarter of its basis.
  - The satellite's weak decoy (6 percent of detections) and vacuum gain.
  - The fibre's 1-decoy signal and decoy, about 70 and 30 percent, lose. Chernoff alone moved the
    fibre's threshold from $`5.35 \times 10^{6}`$ pulses to $`5.71 \times 10^{6}`$.
- **The user's choices.** First: Chernoff by default for both protocols. Then, shown that evidence:
  the tighter of the two per count, each at eps/2, kept. That is a union bound, so each concentration
  step still fails with probability at most eps, and the budgets (Lim's 21 terms, Rusca's (A24)) are
  unchanged.
- **The tighter of the two is the tightest of the three on the fibre; on a satellite pass it is not.**
  CORRECTED by the fix commit (2026-10-30): this line said "on every block measured", and the table below
  rounds the satellite rows to three places, where Chernoff alone and the union look equal. Unrounded,
  Chernoff alone gives more key on both satellite blocks: Liao's pass 226,072 bits against 226,056 and
  the default pass 139,251 against 139,200 (CORRECTED in Round 83: this read 226,073 and 139,201, one bit
  high each; both languages compute 226,072.49 and 139,200, and the page shows those). On a pass
  Chernoff already wins nearly every count, so halving eps costs more than choosing per count gains.

  | Block | Hoeffding | Chernoff | Tighter (default) |
  |---|---|---|---|
  | Fibre threshold (pulses) | $`5.35 \times 10^{6}`$ | $`5.71 \times 10^{6}`$ | $`3.60 \times 10^{6}`$ |
  | Fibre key at the default $`n_Z = 10^{7}`$ (bits) | 5,174,318 | 5,189,863 | 5,214,327 |
  | Liao's pass, share of the published key | 0.546 | 0.751 | 0.751 |
  | Khmelev's session, share of the published key | 0.564 | 0.692 | 0.692 |

- **The inference, tested.**
  - The statistics close 45 percent of the gap to Liao's key and 29 percent of the gap to
    Khmelev's (this said "about half of each gap" until the fix commit; true for Liao only).
  - The two fractions part, 0.75 and 0.69, so what remains is not one shared cause. It is not
    error correction: Khmelev's f_EC of 1.44 would lower this side's key, not raise it.
  - Jinan-1's four passes move from 1.14 to 2.38 times their published keys to 1.35 to 2.62. Those
    keys were computed on 500-kbit blocks, which a whole pass's key exceeds.
- **A pass and a held range.** The default 800 km pass carries 139,200 bits under the union, 139,251
  under Chernoff, the satellite's default since the fix commit (91,475 under Hoeffding). Ten seconds held at that range carry 1,657 bits, and a key needs 7 s, where Hoeffding
  needed 33.

**A third transcription error in the one-decoy bound, found reading (A16) at 300 dpi.**
- **What the paper prints.** `s^u_{Z,0} = 2 ( tau0 (e^k/p_k)(m_{Z,k} + delta(m_Z)) + delta(n_Z) )`,
  with tau0 on the error term only, as (A13)-(A15) derive it.
- **What the code had.** tau0 outside the whole bracket, in Python and in the browser twin. That
  scaled delta(n_Z) down by about a fifth: too small a vacuum bound, too large a single-photon
  bound, so the unsafe direction, unlike the two errors Round 79 found.
- **What correcting it moved, under Hoeffding.**
  - The fibre threshold: $`4.78 \times 10^{6}`$ to $`5.35 \times 10^{6}`$ pulses.
  - The 1-decoy bound on Liao's pulses: 152,598 to 140,400 bits, so the vacuum adds 17 percent, not 8.
  - Rusca's Table I: the 26 dB row under the paper's dead time reads 1.5 percent below, where it
    matched to a few parts in a thousand; the 46 dB row at $`n_Z = 10^{7}`$ reads 5.5 percent below.
- **The table may have been computed the old way.** The bound follows the printed form, the safe
  one, and the test's bands say what it gives.
- **A test that recomputes it.** `test_a16_is_as_the_paper_prints_it` recomputes the single-photon
  bound from the counts by (A16)-(A17) as printed, independently, and shows the old placement gives a
  different one.

**The intensities stayed.**
- Under the default statistics, the shipped pair (0.3416, 0.1417) is 9 percent above the
  two-parameter optimum: mu 0.399, nu 0.098, at $`3.31 \times 10^{6}`$.
- Under Hoeffding it is 2.3 percent above.
- The shipped $`2 \times 10^{7}`$ block clears either threshold, 5.6x and 3.7x. Moving the pair would move every
  asymptotic figure the pages and documents quote, so it is recorded and offered, not done.

**Where it shows.**
- **One control, "Finite-key statistics", for the fibre and the satellite.** Its run parameter is
  `fk_deviation` and its config key `QKDConfig.finite_key_deviation`.
- **The run names its statistics.** Both pipelines emit `qkd_fk_deviation`. The key's facts row and
  the satellite note name the statistics, and the Network tab's finite key does too.
- **The Network tab's comparison paragraph** said the bound gives "the same fraction, 0.56" on
  Khmelev's session. It now gives both statistics' figures.
- **The report, the README, the models document and the references** carry the new figures and
  both papers.

**Gates.**
- **`tests/test_the_finite_key_statistics_are_yin_2020s.py`, new:**
  - the closed forms, at one point by hand;
  - that they hold: 20,000 draws of sums of Bernoulli variables with unequal probabilities, at
    three means, miss the expectation in under eps of draws each way;
  - where each statistics wins;
  - the default;
  - the tighter of the two never worse than either alone;
  - (A16) as printed.
- **Rusca's Table I and Lim's two-decoy rows** are checked under the Hoeffding statistics they were
  computed with.
- **Liao, Khmelev, Jinan-1 and the held range** are checked under both statistics.
- **The browser twin** agrees with Python to $`10^{-9}`$ on every profile and block, under the default.

**CI green on 508447d (six checks), then deployed (`index-BwItQgIl.js`, the bundle a local
client-only build of the same commit produced) and walked in the user's Chrome.**
- **Satellite.** The Parameters panel offers "Finite-key statistics" with its three options, the
  tighter of the two selected.
  - The pass peaking at 800 km carries 139,200 bits, and the run reports `qkd_fk_deviation` tighter.
    The key's facts row reads "Lim et al. 2014 (vacuum + weak decoy), eps_sec 1e-9, the tighter of
    Chernoff and Hoeffding per count".
  - Switched to Hoeffding and restarted, the same pass reads 91,475 bits, and the facts row says
    "Hoeffding, as published". The selection was then restored.
- **The Network tab.** Liao's pass as one block is 241.1 kbit, named with its statistics, and the
  comparison row reads 226,056 against Liao's 300,939, -24.9 percent.
- **Telecom.** 5,214,327 secure bits for the $`10^{7}`$ block under the default.
- **Storage, console and tab.** Nothing was stored, the console was clean, and the tab was closed.
- **The page scan against the deploy.** All thirteen views passed in both fonts.

**The README's screenshots were taken from the deploy and compared.** The satellite Network tab, the
one page whose content this round changed, is committed. The rest are as they were: four came out
byte-identical, and the others differ only in measured timings.

**The fix commit, after the owner's review (2026-10-30).** A fact-check of the deployed pages found three
faults in this round's own changes, and the owner chose the fix:
- **A sentence the template garbled.** The Network tab read "by Lim et al. 2014; the tighter of Chernoff
  and Hoeffding per count's bound": the bound's name and its statistics were joined into one string and
  used as a noun. They are two values now, named apart.
- **"The tightest of the three on every block measured"** held on the fibre only (above, corrected in
  place). On both satellite blocks Chernoff alone gives more key than the union, because a pass's counts
  are nearly all small and halving eps is then pure cost.
- **"About half of each gap"** was true for Liao's pass (45 percent) and not for Khmelev's session
  (29 percent), on the page, in the report and in a test name. The test now asserts each gap's own share.
- **The satellite's own default, the owner's choice.** `QKDConfig.free_space_finite_key_deviation` =
  "chernoff", read by the satellite stage in both languages and by a control of its own on the satellite
  page (`sat_fk_deviation`); the fibre keeps "tighter". The satellite's default pass now carries 139,251
  bits (139,200 under the union) and Liao's pass 226,072 (226,056; CORRECTED in Round 83 from 139,201 and
  226,073). The cross-language test caught the first draft of this: its TypeScript harness called the
  bound without statistics, which falls back to the fibre's default, so the two languages parted until
  the harness named the satellite's.
- **Walked on the deploy** (6098112, bundle `index-CxvMKHsC.js`, CI green on both runs after one rerun of a
  GitHub-side failure to resolve `actions/checkout@v4`, which ran no test). Satellite: its own control,
  `sat_fk_deviation`, defaults to Chernoff and says so; a run completes 6 of 6 stages with 139,251 secure
  bits and `qkd_fk_deviation` chernoff; the Network tab's sentence and the 45 and 29 percent read as
  written, and Liao's row 226,072 bits (-24.9%). Telecom (fibre): 5,214,327 bits, "tighter", unchanged.
  Console clean, nothing stored, tab closed.
- **Every export and UI function, in a headless browser** (downloads into a scratch folder, not the
  owner's browser): 329 checks pass on 11 routes, 68 files of the right type and values. 21 fail, from five
  causes, none from this fix: the known bare "metric" log lines; the benchmark CSV header built from the
  first row only, which drops fields later rows carry (the JSON keeps them); the agent's download giving its
  disabled reason only on hover; the Validations download enabled before any run; and the 3D view rebuilt
  on every render during a run (20 to 26 WebGL contexts per Start). All five are rows for the defects round.


## Round 83 - overclaims, licences and IR 8547 final (2026-10-30 to 2026-10-31)

**Status.** Drafted in a scratch copy on 2026-10-30 and landed on 2026-10-31 on the branch
`round83-overclaims`, cut from `main` at 10409fd, where PR #78's statistics fix and PR #79's
confidentiality guards had already merged. The draft was reconciled with both before it landed. The
deploy, the walk and the merge are recorded here when they happen.

**Why this round exists.** The audits of 2026-10-30 (five page fact-checks, a review of private
inference against current research and the shipped licences, a QCNN review, a documents audit and a
re-check of the 2026-10-06 items) found public text that claims more than the code does. This round
changes words only: labels, docstrings, comments and documented facts. Where a fix needs a change of
behaviour, the words now say what the code does today and the change is listed below as deferred.

**The history was rewritten on 2026-10-29.**
- Paths were removed from the whole history, and author and committer identities were normalised.
- The old commits stay reachable through GitHub's pull refs, which a history rewrite does not
  change.
- 84 own-repository commit ids cited in this register and in `docs/verification-log.md` no longer
  resolve on `main`. They are left as written; each maps to its rewritten commit through the
  rewrite's commit map, which is kept outside the repository. Hugging Face revisions and upstream
  pins are not repository commits and are unaffected.

**The user's decisions of 2026-10-30.**
- **Finite-key statistics.** Chernoff alone on the satellite, and the tighter of the two on the
  fibre, as a fix commit on PR #78. That is a change of behaviour, outside this round's edits. It
  rests on the correction to Round 82 below: on the satellite blocks the union bound loses to
  Chernoff alone. Done: the fix commit (6098112) merged with PR #78 on 2026-10-30.
- **The companion site.** Its URL is dropped; the site is named, not linked. Done in PR #79.
- **NIST IR 8547.** Brought to its final text in this round.
- **QCNN.** Option 1 plus option 2T, and the half-angle encoding results, are deferred to the
  defects round. Option 1 describes the binary circuits as tree-tensor-network classifiers with
  QCNN-style shared filters and pooling. Option 2T rebuilds the telecom circuits on Hur et al.'s
  SU(4) block over overlapping bonds, at both widths, and republishes both artefacts. This round
  states only the facts below, which hold today.
- **SMAP/MSL.** Handled in this round's licences part. No source states the registry's label "US
  Government work (17 U.S.C. 105)": the upstream LICENSE claims Caltech copyright, and JPL is
  managed by Caltech.

**The user's decisions of 2026-10-31.** Republish every Hugging Face artefact this round's wording
reaches, with the four evaluation samples whose generator wording changed and will not change
again; Telemanom's sample waits for Round 84, which changes the sentence it would carry. (The walk
then found Telemanom's old sentence on the satellite page, and the owner had it republished the same
day; see below.) On
5G-NIDD the republish also carries the corrected `export_report.json` (`opset` null rather than 0,
fixed in the repository two rounds ago and never republished).

**Corrected, by theme, with the evidence.**

- **Standards.** NIST IR 8547 is final: October 2026, announced 2026-10-27, doi:10.6028/NIST.IR.8547
  (Moody, Perlner, Regenscheid, Robinson and Cooper). Read in the final PDF on 2026-10-30:
  - Tables 2 and 4 mark every quantum-vulnerable signature and key-establishment scheme (ECDSA and
    RSA at 112 bits or more, EdDSA at 128 or more; finite-field and elliptic-curve DH and MQV, and
    RSA, at 112 or more) "Deprecated after 2030" and "Disallowed after 2035", so P-256 and RSA-3072
    are deprecated after 2030 as well;
  - it replaces SP 800-57 Part 1's projected disallowance of 112-bit schemes on 2031-01-01;
  - its section 4 leaves the earlier EO 14412 and OMB M-26-15 deadlines for high value assets and
    high impact systems in place.

  Carried by the report's problem statement and its reference, by the references (a new standards
  entry, the EO 14412 entry, and superseded notes on three dated entries) and by this register's
  Round 58 row. Also re-read: the CNSA 2.0 FAQ Ver. 2.2 is the same PDF, byte for byte, at both
  addresses in use, and NSA's sentence that it "does not support the usage of QKD or QC" is on its
  QKD and QC page (archived copies, read 2026-10-30; nsa.gov refuses scripts).
- **Keys, and "information-theoretic".** Nothing in this project is information-theoretically secure
  as run.
  - In the browser no QKD bit reaches any key: the session key comes from the PQC handshake alone.
  - The MCP "QKD-domain" input is a fixed 32-byte constant, in the browser and in the full
    deployment's API.
  - The Toeplitz+QLHL combiner's seed is SHAKE-256 of its own inputs (`src/qsh/pqc/transport.py`),
    where Giestinhas and Spiller (arXiv:2603.26907) need a seed uncorrelated with the input.
  - Only the full deployment's own QKD path folds 256 or more QKD bits into its key, by HKDF-SHA256.
- **The quantum channel is simulated, said where the report did not.** Its satellite subsection now
  opens on a simulated downlink and ends "figures of the channel model, not of a link". Its table of
  what is real and what is simulated gains E91/CHSH, the satellite downlink, the QRNG source and the
  QOTP and QCNN circuits, and QSDC moves from "computed" to "simulated". The QRNG's "quantum
  measurement" is a Born-rule draw from a seeded pseudo-random generator in both tiers, unless the
  full deployment opts into its online hardware source.
- **Privacy claims that do not hold as implemented.**
  - PSI: an HMAC of both lists under the one session key both banks hold. Over a small identifier
    space either bank can hash every candidate and read the other's list, the naive-hashing failure
    of Pinkas, Schneider and Zohner (USENIX Security 2014, section 1.1). What holds: no third party
    sees either list, and the channel is protected by the PQC session. A production PSI would use an
    OPRF-based protocol.
  - Federated masks: in the browser every pair's mask is an HKDF output of the one session key,
    which the aggregator holds; in Python the default pair keys are public constants. The masks
    cancel exactly and hide nothing from a holder of the session key, where Bonawitz et al.
    (arXiv:1611.04482) derive each pair's mask from a key agreement between that pair.
  - Medical CKKS: each layer is decrypted in the client, ReLU and pooling run in plaintext, and the
    CNN's argmax is taken in the clear; the garbled-circuit argmax runs on the WDBC logistic
    regression.
  - Python secret inference: the bias plus mask is a scalar that TenSEAL broadcasts to every CKKS
    slot, so slot differences expose each product and the client recovers the weight row in one
    query. Confirmed locally on 2026-10-30; `tests/test_mpc.py` reads slot 0 only. Until the fix,
    the text says the masking protects slot 0 only and the conversion is not model-private.
    Fixed in Round 84: every slot is masked independently (`src/qsh/fhe/masking.py`), and
    `tests/test_r84_c1_slot_masking.py` decodes all slots with the client's key.
  - Genomics: the CKKS step is a sign test on 8 of the 313 PGS000004 variants (weights split into
    minus and plus half, bias 0). PGS000004's method is hard-thresholding stepwise forward
    regression at $`p < 10^{-5}`$, not genome-wide significance.
  - Satellite: no homomorphic or MPC stage runs on the page; its anomaly score is a plaintext dot
    product over a telemetry window.
- **Models.**
  - The published `telecom_ids.qml` is a 200-tree RandomForest in ONNX. The quantum-kernel SVC
    (0.832) and the QNN (0.467) are not run by the page, and the SVC's fidelity kernel equals the
    classical product kernel $`\prod_i \cos^2((x_i - x'_i)/2)`$, to $`2.2 \times 10^{-16}`$ on 200 random pairs.
  - The trained QCNNs are trees of two-qubit blocks on disjoint pairs: a chain of $`2 \times 2`$ density-matrix
    maps reproduces all six shipped artefacts to $`1.6 \times 10^{-6}`$. Bermejo et al. (PRX Quantum 7, 020304,
    2026) apply through Sec. IV.B, classical data in a product angle embedding, which the published
    PDF shows fully classically simulable at 8 qubits; the references had cited the
    random-initialisation result of Sec. III.A instead, as the reason logistic regression wins. That
    is measured, not predicted: logistic regression beats every QCNN on the same split (paired
    McNemar $`p = 0.012`$ on finance, 0.031 on medical, $`3.7 \times 10^{-57}`$ on telecom; QCNN review, 2026-10-30).
  - Nothing on the QCNN path is encrypted, so no "QHE" label belongs on it, and genomics and
    satellite run only the untrained QOTP and Clifford+T comparison circuit, which is not a QCNN.
- **Numbers and wording.**
  - "Exactly": the OPS-SAT student's and teacher's AUC-PR are 0.968055 and 0.968107, equal to four
    decimal places.
  - The encrypted students have 33 to 3,226 parameters; 20 was the retired linear OPS-SAT student.
  - "Held-out": finance's and medical's 400 plotted rows are the demo model's own fitting rows;
    telecom's "600 held-out (300/class)" is 600 of 2,400 rows, about 75 per class; "3200 held-out"
    is the whole corpus.
  - The 1-10 s "interactive window" has no source, and the code tests only that a run takes at most
    10 s; a 0.13 s run is below the window, not inside it.
  - Satellite event-wise F0.5 is 0 since the Round 71 retrain (tp 0, fp 2, fn 3); 0.714 and 0.455
    were the two leaky runs before it.
  - The free-space QSDC threshold at 800 km is about $`6.5 \times 10^{-5}`$, with $`g = 532.66`$ from 27.26 dB: the
    channel's 32.21 dB less the station's 7.96 dB of optics, plus the detector's 3.01 dB, recomputed
    in `channel.py`. The 37.0 dB, $`g \approx 5{,}000`$ and $`5.5 \times 10^{-6}`$ the references still carried were Round
    75's.
  - The GFP paper's "more than 30%" and "up to 4%" are F1 points in its Table 5, not relative
    shares: on HI-Small, multi-hop patterns add 1.3 to 5.8 points.
  - HEonGPU is a build-gated reference adapter with no Python API and no measured run here; CROSS is
    not in the repository.
  - Art. 50: Regulation 2026/1744 keeps Art. 50(1) applying from 2 August 2026, with a grace period
    to 2 December 2026 for Art. 50(2) systems already on the market, and Chapter VII has applied
    since 2 August 2025. Whether this demo was on the market before 2 August 2026 is not recorded,
    so the report no longer says the transitional provision applies to it.
  - Citations: the WDBC credit is UCI's (Wolberg, Mangasarian, Street and Street, 1993); Ortega and
    Martin-Delgado use teleportation-based QHE with no classical FHE, and their 0.967 is a binary
    MNIST task whose encrypted inference is shown on five samples; arXiv:2607.11969 tests best-of-N
    inflation of the metrics that replaced point adjustment and names no event-wise F-score, so it
    does not support the satellite card's "instability" sentence; Wang, Fok and Thing's 99.61 and
    99.71 percent are malicious-against-benign accuracies.
- **Novelty.** Homomorphic evaluation in a browser exists: node-seal, which this demo uses,
  evaluates in the browser and is benchmarked in three, and Attrapadung et al. (AsiaCCS 2018)
  shipped two-level homomorphic encryption in WebAssembly. What the searches support is narrower: no
  peer-reviewed 2025-26 report of encrypted neural-network inference in a browser tab. The
  composition sentence is unchanged; the paragraph before it now says this, in the report and in the
  references.
- **This register's own Round 82 text.** Both lines are annotated where they stand, and the report
  and the log are corrected to match.
  - "The tighter of the two is the tightest of the three on every block measured" is false on the
    satellite blocks. Each statistic runs at eps/2 inside the union bound, so Chernoff alone gives
    slightly more key there: 226,072 against 226,056 bits on Liao's pass (recomputed 2026-10-30),
    139,251 against 139,200 on the 800 km pass. The user's satellite decision above rests on this.
  - "The statistics account for about half of each gap" is 45 percent of the gap on Liao's pass and
    29 percent on Khmelev's session. The satellite page's copy of that sentence, the bound named
    beside it and the same phrase in `tests/test_the_satellite_block_is_a_pass.py` were corrected by
    the PR #78 fix commit (6098112), which changed the satellite default they describe.
  - Two counts in that fix commit were one bit high: Liao's pass under Chernoff as 226,073 bits, and
    the default pass under the union as 139,201, in the configuration's comment, the bound's module
    docstring and a comment beside it, `docs/models-and-benchmarks.md`, the report and two lines of
    the Round 82 fix block above. Both languages compute 226,072.49 (the 4,000-step oracle,
    226,072.54) and 139,200, and the page shows 226,072 and 139,200. All are corrected, and the
    Round 82 lines are annotated where they stand.
- **Earlier rows.** The Round 58 IR 8547 row carries a superseded note. The WS4(c) status says the
  random Clifford words are verified at depths 8, 12, 20 and 30, one seed each
  (`tests/test_qhe_fhe.py`), not "to depth 30 across seeds". The Julia decision's pointer names
  `docs/development.md`, where Round 80 moved it, and the declined QOT-figure item notes that its
  reopen condition names `TwoPartyDiagram.tsx`, which Round 80 replaced.

**References added**, each read at its primary source on 2026-10-30 (`references/REFERENCES.md`,
"Round 83 additions", and its standards list):
- Huang, Maeng and Suh, arXiv:2604.00169 (ISPASS 2026), cited by the use-case pages with no entry;
- Yugay, Cui, Pei and Zaytsev, arXiv:2602.00672, cited by
  `references/model-choice-vs-2026-practice.md` with no entry;
- Pinkas, Schneider and Zohner (USENIX Security 2014), Bonawitz et al. (arXiv:1611.04482; IACR
  ePrint 2017/281) and Attrapadung et al. (AsiaCCS 2018), which ground the PSI, aggregation and
  novelty corrections;
- NIST IR 8547 final.

**Deferred to the defects round**, because each needs a change of behaviour:
- masks in every CKKS slot of the server tier's conversion (ring-uniform, with noise flooding), and
  a test that decodes all slots;
- a key agreed per pair for the federated masks, in both tiers;
- an OPRF-based PSI;
- QCNN option 1 plus 2T and the half-angle encoding, with retraining and republishing;
- the full deployment's `/api/benchmark`, which still computes and returns the retired advantage
  score;
- in the browser, `explanation_is_of_reported_class` set from the backend that surfaced the class
  (it is always false today, which is wrong on the CKKS path), and the signed record's `fhe` and
  `mpc` fields naming what each flow ran rather than the in-browser backends on every use case;
- the full deployment's QCNN verdict sentence, a literal that is true of the two artefacts that path
  loads today, computed from the artefact;
- the data files the licence check found short (`DATA_LICENSES.md` sections 2, 2b and 2c): the
  SMAP/MSL sample served without a grant, the medical overlay's "cannot be redistributed" text, the
  licence links, change notices and credits the shipped files and Hub cards lack, gnomAD's
  no-re-identification condition, the 1000 Genomes citation, and a stated licence for the data and
  weights generated here.

**Regenerated, and republished.** `models/metrics.json` carries the three prose fields whose trainer
wording changed (`finance_aml.gbm.baseline_gap_note`, `telecom_ids.qml.framing`,
`telecom_ids.nidd.baseline_gap_note`), written from the trainers' own literals with no retrain, and
`web/src/lib/config.defaults.json` and the report's licence table are regenerated from them. Four
evaluation samples are regenerated from their corpora by `scripts/prep_model_inputs.py`, and only
their wording changed: finance's teacher and student (`provenance` and `split`), the OPS-SAT teacher
(`expected.note`, and the `split` key it now carries) and telecom's QML model (`provenance`, and
`split`). A regenerated sample invalidates its pin, so on 2026-10-31, with the owner's approval,
`scripts/publish_hf.py --public` republished all 11 published models with cards regenerated from
the registry, and re-pinned each:
- the four with new samples: `finance_aml.gbm` 2df9186, `finance_aml.student` 64a1775,
  `satellite_comms.opssat` 4882460, `telecom_ids.qml` 2173185;
- the seven whose cards lagged this round's wording, the card the only file changed:
  `medical_fl.resnet18` 1102412, `medical_fl.resnet50` fda4caf, `medical_fl.student` d8a1d54,
  `satellite_comms.opssat_student` a248ee5, `satellite_comms.telemanom` cf55d9d,
  `satellite_comms.student` bbdaf67, and `telecom_ids.nidd` f07f067, which also carries its
  corrected `export_report.json`.

**Telemanom, a second time.** Walking the deploy, the satellite page's run log and its SHAP section
printed the Telemanom sample's `provenance`, fetched from the Hub, ending "Unlike the NASA SMAP/MSL
sample this page uses for the FHE/MPC pipeline", next to the page's own "no FHE or MPC stage runs on
this page". The repository's generator had been corrected; the published sample had not, because
this round had left it for Round 84. With the owner's approval it was regenerated (the `provenance`
the only field changed; the windows and the z-score constants are the published ones) and
republished: `satellite_comms.telemanom` 0cb46a7, `eval_sample.json` the only file changed. A text
the browser fetches is checked where the browser fetches it.

Each commit's changed files were listed from the Hub's tree at the old and new revisions, and they
are exactly the files named above. Every pinned card returns 200 and hashes to the local file; every
pinned sample returns 200, except `satellite_comms.student`'s, which the registry declares absent
(`eval_sample_reason`), as it was at the old pin. All 11 repositories are still public: the script
sets visibility on every run, so a republish without `--public` would have made them private.
`tests/test_an_evaluation_sample_says_which_split_it_is.py` no longer lists the two rebuilt samples
among those built before Round 71.

**Still waiting on a regeneration.**
- Telemanom's sample, once more: its corrected `provenance` names the SMAP/MSL sample the page's
  anomaly step scores, which Round 84 replaces, so that round regenerates and republishes it again.
- `web/public/data/satellite/telemetry.json`. Its generator (`scripts/prep_real_kaggle_data.py`)
  needs the Kaggle download, which is not on this machine, so its `provenance` field was set to the
  generator's own constant, `SAT_PROVENANCE`, which is what the generator writes. That constant was
  first asserted equal to the registry's, and no other field changed. Round 84 deletes the file,
  and the header of `data/satellite/smap_msl_telemetry.tsv` goes with it.
- The `real_2d.json` overlays' provenance, attribution and licence texts
  (`scripts/prep_real_data_2d.py`), including the medical text `DATA_LICENSES.md` section 2b names.

The six QCNN weight files' `note` still omits the CUDA-only caveat the trainer now states, until the
next retrain.

**Changed in the README and the report together.** The report's flowcharts are held equal to the
README's by `tests/test_the_report_figures_match_the_readme.py`, so these nodes changed in both:
- "Key possible? ... E91: CHSH S above 2" now ends "E91: key rate above 0" on the four use cases
  with a fibre QKD stage: the device-dependent rate reaches zero at $`S = 2.27`$ at the shipped
  error-correction efficiency of 1.16, before S falls to 2, so the rate decides;
- the satellite's QKD node now reads "Free-space QKD, simulated: a model of the Micius downlink", and
  its telemetry node "Telemetry sent directly over the simulated quantum channel";
- the QSMPC-FHE comparison node on genomics and satellite names the "untrained QOTP and Clifford+T
  circuit" instead of "QOTP and QCNN";
- genomics' private-inference node names the "CKKS sign test on 8 of the 313 variants" instead of a
  polygenic risk score.

**Walked on the deploy** (2026-10-31; CI green on both runs of 7c412a4 and of a1cd874; a fresh tab with
a cache-busting query, the sidebar state untouched, the console clean on every page, the tab closed
afterwards):
- 7c412a4, bundle `index-v7OBEFF0.js`. All 11 new `hf_revision` pins are in the served bundle and none
  of the four they replaced, by set difference against `config.defaults.json`. No page links to
  another site.
  - `/`: the browser's session key comes from the PQC handshake alone; the combiner is
    "computational, not information-theoretic"; the QSMPC row names the untrained comparison circuit
    "that predicts nothing"; the PSI row says both banks hold the HMAC key.
  - `/usecases`: the keyed-hash PSI, the masks that cancel exactly, the sign test on 8 of the 313
    PGS000004 variants and the simulated free-space downlink.
  - `/validations`: the MCP card's fixed QKD-domain constant ("not a QKD key", "No model and no tool
    runs"), and the companion demo named, not linked.
  - `/value`: both IR 8547 rows read "NIST IR 8547 (final, Oct 2026), Tables 2 and 4", with RSA-3072
    and P-256 in the 2035 row; the FAR row reads "FAR proposal due" and the legend "a rule ordered
    but not yet proposed"; "initial public draft" and "draft only" are gone.
  - `/orchestration` names the keyed-hash PSI; `/agentic-ai` redirects to `/usecases`, as it has since
    the first commit.
  - Finance, 9 of 9 stages: both published models load at their new pins (2df9186, 64a1775), the
    verification prints the sample's new split ("the last 30 percent of the transactions in time
    order"), and the student is tagged "CKKS-evaluable".
  - Medical, 8 of 8: the FHE stage names "CNN layers under CKKS 4x14x14" and "decrypted between
    layers", the federated baseline reads "untrained (every row class 0)", the three models load at
    1102412, fda4caf and d8a1d54, and the mask limitation is stated in the caption and in the flow.
    The model card's only "end to end under CKKS" is "but not end to end under CKKS".
  - Genomics, 8 of 8: the comparison row names the untrained circuit, and no polygenic-risk-score
    claim is made for the CKKS step. Its metrics table prints `published_model_status unavailable` for
    a use case that publishes no model, which the diagram renders as "none registered for this use
    case"; the value's wording is left for the defects round.
  - Telecom, 6 of 6: 5,214,327 bits under the fibre's "tighter"; the model reads "Random-forest
    QKD-attack classifier, with quantum-kernel SVC and QNN comparisons"; both models load at 2173185
    and f07f067, and the verification prints the sample's split, "the held-out quarter of the seed-42
    stratified split, whole".
  - Satellite, 6 of 6: 139,251 bits under Chernoff; the OPS-SAT models load at 4882460 and a248ee5;
    "no FHE or MPC stage runs on this page"; the Network tab's Liao row reads 226,072 bits (-24.9%).
    The run log and the SHAP section still printed Telemanom's old provenance sentence, which the
    second republish above corrected.
- a1cd874, bundle `index-Cp3Y00lh.js`. Telemanom loads at 0cb46a7, and the old pin is absent from the
  bundle; the satellite run log and SHAP section print the corrected sentence and no "FHE/MPC
  pipeline"; 6 of 6 stages, 139,251 bits.


## Round 84 - the defects round, the 2026-10-31 sweep, and the owner's decisions (2026-10-31 to 2026-11-01)

**Status.** Branch `round84-defects`, cut from `main` at b5511df (the history rewritten on 2026-10-31,
below). The defects round drafted on 2026-10-30 rebased onto it without a conflict; eight research
agents then re-swept every page against post-August-2026 sources (reports kept outside the
repository), and twelve implementation agents, each in its own worktree, and the integrator fixed
what they found. The deploy, the walk and the merge are recorded at the end of this section.

**The user's decisions, 2026-10-31 and 2026-11-01.**
- Scope: every group the sweep found (security and licences, bugs, model and data fixes, wording and
  documents) goes into this round.
- Satellite: add a two-basis mode and compare like for like with the flown keys.
- Genomics: switch from PGS000004 to PGS000072 (CC BY 4.0) with real, cited 1000 Genomes genotypes,
  after a fact-check of what the page served and the alternatives.
- The ANU QRNG is ported to the current API with a key read from the environment only.
- Downloads: the official Apache-2.0 text, liboqs-python 0.16.0.2, onnxruntime-web 1.31.1, and the
  PGS Catalog and Ensembl data the genomics switch needs.
- Fibre: make both intensity pairs selectable, the shipped pair staying the default.
- Documents: fold the consolidation into this round.
- Privacy: build both constructions Round 83 deferred in this round, an OPRF-based PSI and a key
  agreed per pair of clients for the federated masks (2026-11-01).
- Data and weights the repository generates: the repository's own Apache-2.0 (2026-11-01).
- Hugging Face: republish all 11 repos with the final list, public (2026-11-01).

**The history was rewritten again on 2026-10-31.** Four reference PDFs with no redistribution grant
(two arXiv papers under arXiv's non-exclusive licence, a CC BY-NC-ND paper and a web page), removed
from the tree long ago, and a superseded arXiv copy stored under a journal version's path, were
removed from every branch with `git filter-branch`, verified in a scratch mirror (main's tree byte
for byte unchanged, 647 commits, authors, dates and messages identical; the only tree differences on
any branch were those five deletions). Main was force-pushed (9edf4cb became b5511df), the 69 merged
round branches were deleted on GitHub, and a backup bundle and the old-to-new commit map are kept
outside the repository. GitHub still serves the objects through the 80 pull-request refs, which only
GitHub Support can drop; the owner holds a drafted request. Commit ids cited in this register before
2026-10-31 no longer resolve on `main`; each maps through that commit map.

**Security and licences** (48383d9).
- ML-DSA verification rejects a public key of the wrong length, and an oversized signature, before
  liboqs sees them: advisory GHSA-w696-4vrr-x6x3 (2026-10-28) shows liboqs-python up to 0.16.0.1
  zero-padding a short key, and an ML-DSA key of 32 bytes or less accepting forged signatures. The
  floor is liboqs-python 0.16.0.2 (`pyproject.toml`, `requirements-core.txt`). **Read again on 2026-11-25** at the
  repository's published advisories: the API image's liboqs 0.16.0 already has the fixes for GHSA-jr5q-r9qx-v738
  (NTRU `encaps_derand`) and GHSA-5c97-hp95-vg56 (FrodoKEM's value barrier), both up to 0.15.0; GHSA-wh5q-mpc8-67wf
  and GHSA-xv6c-h66p-6mfq (LMS verification and signing, up to 0.16.0, fixed in 0.17.0, not yet released) do not
  reach it, since `docker/Dockerfile.api` builds with liboqs's defaults and 0.16.0's `.CMake/alg_support.cmake`
  declares `OQS_ENABLE_SIG_STFL_LMS` OFF. **Read again on 2026-11-29:** GHSA-4v62-6gqr-8xw7 (published 2026-11-25,
  medium; an out-of-bounds read in SLH-DSA signature verification, fixed only in the unreleased 0.17.0) is compiled
  into that liboqs, whose defaults build SLH-DSA, but no path reaches it: the crypto-agility registry offers ML-DSA-65
  and ML-DSA-87 alone for signatures (`src/qsh/orchestration/crypto_agility.py`), and every `verify` takes its
  algorithm from that registry. **Read again on 2026-12-01:** GHSA-454p-339c-wp9p (published 2026-11-25, high; an
  out-of-bounds read in CROSS signature verification, the signature read before its length is checked) lists
  versions up to 0.15.0 and main as of 2026-03-30, but its fix (liboqs#2555, 2026-09-09) is 34 commits after the
  0.16.0 tag, and 0.16.0's `.CMake/alg_support.cmake` turns CROSS on by default, so the image's liboqs compiles it;
  it is fixed only in the unreleased 0.17.0. The 2026-11-29 sentence above was not true of the MCP channel, which
  verified with the algorithm its message named. Only a holder of the channel key could write that name, and a
  public key of ML-DSA-65's 1,952 bytes is refused for every CROSS parameter set (77 to 153 bytes) before liboqs
  runs, so neither advisory was reachable. Since 2026-12-01 the channel verifies with the sender's own algorithm and
  refuses an envelope naming any other (`tests/test_r86_mcp_signature_alg_is_the_senders.py`).
- LICENSE is the official Apache License 2.0 text again (SHA-256 cfc7749b...); the file was a
  shortened copy that GitHub could not identify. A test pins it.
- `make check-secrets` fails when reachable history holds a PDF the tree has dropped.
- Hub cards name licences by the Hub's identifiers where they exist and carry a license_link
  otherwise; a plaintext card no longer claims a distilled student runs encrypted.
- OPS-SAT-AD is pinned to version 1 (record 12588359); 5G-NIDD's sample states how its rows differ.

**The drafted defects round** (de1111c), rebased onto the rewritten `main` without a conflict.
- The server tier's CKKS-to-sharing conversion masks every slot and reports the view's statistical
  distance and the flooding margin; the secure-summation field is chosen from the inputs' range in
  both languages; the control plane's channel time is the key block's; the relay counts pass pairs at
  the page's own finite key; model cards carry measured baselines; the Validations download waits for
  a result; the sidebar's contrast and underlined links.
- The medical QCNN reads its artefact's raw columns in its units at $`c = 0.5`$; the telecom circuit is
  Hur et al.'s SU(4) block over overlapping bonds; the two 9-wire artefacts are deleted.
- Held-out encrypted figures: finance 8,192 rows, medical 171, telecom 600. The overlays carry a
  licence link and a change note.
- From the Round 83 walk: the benchmark CSV's header is the union of every row's fields; the agent
  download says why it is disabled; the 3D view releases its WebGL contexts;
  `published_model_status` distinguishes "none" from "withheld"; the medical diagnosis means one class
  whichever backend produced it; every node check script is run by the suite.

**The sweep of 2026-10-31, by area** (8307eac, aa293ab). Eight research agents re-checked every page
against post-August-2026 primary sources; six implementation agents fixed what they found.
- **Satellite.** A finite key can be counted on both bases, each at half the failure probability (a
  union bound), as the flown keys were: Liao et al. distil theirs from all matching-basis signal
  detections, and Khmelev et al. divide their data between X and Z. Liao's pass carries 450,923 bits
  on both bases under Chernoff (1.50 of the published 300,939) and 325,556 under Hoeffding (1.08); on
  one basis 226,072 and 164,183. 95 percent of the drop from the pass's asymptotic key (462,290 bits)
  to the one-basis finite key is the basis convention. Khmelev et al.'s final key is 310,400 bits
  (629,000 before their detector-mismatch analysis, at an error-correction efficiency of 1.44): the
  model gives 1.40 of it on one basis and 2.80 (868,462 bits) on both. One basis stays the default.
  ETSI GS QKD 015's `eskr` is the rate after the KME's own consumption, which this model does not
  have, so it equals `skr`; the application's draw is `expected_consumption`. The Python QSDC stage
  says when a run is withheld because too few check carriers certify an error rate. The ANU QRNG is
  ported to the current AQN API, with the key read only from `QSH_ANU_API_KEY`. Vergoossen et al.,
  Khmelev et al. and Jinan-1 are cited to their journal versions.
- **Genomics.** The whole polygenic score runs under CKKS in both languages, compared with the 90th
  percentile of the score over the bundled individuals, a demo cut and not a clinical threshold. The
  browser's secure-summation step refuses a field too small for the pooled total. (The score itself
  changed afterwards; below.)
- **Finance.** The model reads four columns (amount, cross_border, night_tx, new_payee). The two it
  dropped, `device_risk` and `geo_mismatch`, are built from PaySim's balance columns, which the
  dataset's description says must not be used for fraud detection, because a fraud is cancelled;
  with them the score was partly reading the label.
  The API accepts the four, or the eight it accepted before, and refuses anything else. The published
  ceiling is MEGA v3's Multi-FraudGT, 0.7581 (Table 16, TMLR 08/2026), not v2's 0.7401. Trees are
  described as running under TFHE, not as infeasible.
- **Medical and telecom.** Every CKKS decryption masks the slots it does not return and floods them
  before decrypting (`decryptOutputs`), and each layer's bias is added under encryption. Dense layers
  are packed one ciphertext per layer: the student's dense layers take 12 rotations instead of 136,
  and the whole student 28 instead of 152 (126.8 ms against 554.2 ms in node; a browser figure is
  below). Without the published weights the page refuses instead of inventing a kernel. The
  telecom page says its IDS scores synthetic telemetry generated in the tab. OptiQKD's log names the
  bound it searches and states that nothing it finds is applied: at its tuned intensities the
  default block carries 6.4 percent less composable key.
- **Pages.** A BB84 Validations run that aborts (an eavesdropper fraction of 0.45 or more at 50 km)
  no longer raises an HTTP 500 in the API; the regulatory clock's federal rows, the Overview's
  OptiQKD wording and BSI's position are stated from their sources; the satellite card puts its
  F0.5 in context.
- **Documents and report.** The fibre flowcharts gate on secure key bits above zero, not on a QBER
  of 0.11; the Explainability node is solid on all five pages, because the browser computes exact
  linear SHAP on each; the report's crypto table splits the MPC row (the argmax in the browser,
  ReLU and argmax in the full deployment); `telecom_ids.qml` prints its measured macro F1; the SoK
  figure is 5 of 21 frameworks (ePrint 2026/935, revised 2026-10-23); RFC 10024 is cited as
  verified.

**The finance QCNN at four wires** (dfa93b1). Retrained on the four columns the linear model reads,
under the protocol pre-registered on 2026-10-30, kept unchanged ($`c = 1`$, tree, 3 layers, 120 epochs,
validation-F1 checkpoint). Held-out minority-class F1 0.2286 against the logistic regression's
0.4390; they disagree on 6 test rows, exact McNemar $`p = 0.21875`$. Over five seeds the QCNN's mean F1 is
0.4218 and it leads on two; no winner.

**Genomics scores PGS000072, and the satellite page drops SMAP/MSL** (f5c3055).
- PGS000004 (PRS313) is not used: its effect weights appear only in the supplementary data of an
  article licensed CC BY-NC-ND 4.0 (Mavaddat et al., AJHG 104(1), 2019; checked at Europe PMC,
  PMC6323553). The page scores PGS000072 instead (Graff et al., Nat Commun 12:970, 2021, CC BY 4.0):
  183 of its 187 variants, with the four that have no 1000 Genomes genotype declared unscored rather
  than filled in. The genotypes are the 1000 Genomes Project's, fetched through Ensembl release 116
  and credited to Nature 526:68-74 (2015). At the 49 positions PGS000072 shares with PGS000004 they
  equal the genotypes read from the 1000 Genomes VCFs for all 2,504 individuals. The external
  baseline is PPM002038's AUROC 0.637, cited and not measured. A new finding,
  from real genotypes: above a cut at the panel's 90th percentile, 39.1 percent of East Asian
  individuals against 4.0 percent of European ones, driven largely by rs10979327 (odds ratio 3.85).
  The overlay's axes are gnomAD's eas and nfe groups. `DS_PGS_CATALOG` is marked publishable, which
  matches its licence and publishes nothing, because no Hub repository is registered for genomics.
- The NASA SMAP/MSL telemetry file, for which no source grants a data licence, and the script branch
  that wrote it are removed. The full deployment's CKKS anomaly check scores a bundled OPS-SAT-AD
  segment, a byte-identical copy of the browser's payload, whatever QSDC did.

**Both intensity pairs are selectable, and one runtime for ONNX** (a517782).
- The user's choice. The fibre source's pair is one of two, chosen on the Parameters panel or by a
  run's `qkd_intensities`: the default 0.3416 / 0.1417 carries more key on the default $`10^{7}`$-bit block
  (5,214,327 bits against 4,977,636 at 50 km), and 0.399 / 0.098 needs the fewest pulses before any
  key exists (3,312,035 against 3,595,158, under the default statistics). The pair reaches the block,
  the model, the bound, the security facts, the distance chart and OptiQKD's baseline in both
  languages. The test runs both stages at both pairs, and it failed when seeded with a browser stage
  that ignored the choice. Writing it found the second pair's key quoted as 4,977,637: the run
  reports whole bits, 4,977,636 (the bound gives 4,977,636.9).
- onnxruntime-web 1.31.1 for the app and Transformers.js, through an npm override: the bundle carries
  one wasm set where it carried two versions.
- The satellite overlay and the registry's satellite sample text name OPS-SAT-AD version 1 (record
  12588359), which the concept DOI no longer resolves to. The Telemanom evaluation sample says the
  page's anomaly step runs in plaintext in the browser and under CKKS in the full deployment.

**One owner per documented fact, and three behaviours Round 83 deferred** (f5f1fce).
- Documentation consolidation (audit 83 section 4): twelve facts that three or more documents
  restated now have one owner each, which holds the complete statement, and every other copy is a
  clause and a link: what each step protects in the browser and in the full deployment (one table in
  `docs/threat-model.md`), which pages encrypt, the QKD key blocks and what ct/pt measures
  (`docs/models-and-benchmarks.md`), the trained QCNNs (`docs/use-cases.md`), the per-industry models,
  the telecom forest and the finance gap (`docs/findings.md`), NSA and BSI on QKD
  (`docs/pqc-roadmap.md`, whose finance section is gone), the retired composite
  (`references/security-scoring-fact-check.md`), the provenance badge, the WebGPU figures, the
  full-tier commands and the submodule table, once each. Corrected on the way: the report gave the
  trained QCNNs 7 or 8 qubits (finance runs at 4); `deployment.md` named `!reset` where the override
  file uses `!override`; `findings.md` introduced four caveats as three; `models-and-benchmarks.md` said
  the relay's keys are asymptotic; the scoring note said the badge has five states. Formulas in seven
  reference notes moved to MathJax. Gate: `tests/test_r84_docs_one_owner_per_fact.py`.
- The full deployment no longer computes the retired quantum-advantage score for a run: the
  comparison stage's artifact, which reaches the ML-DSA-signed summary, and `/api/benchmark` return
  `advantage` as null, as the browser has since 2026-10-23.
- On the CKKS path the SHAP panel now says its bars explain the reported class. The flag was false on
  every run, so the panel called a class "a different computation" when CKKS had evaluated the very
  model the bars explain and reported its argmax. It follows the backend that surfaced the class.
- The signed record's `fhe` and `mpc` fields name what the run executed, from its own measurements:
  satellite records neither, telecom CKKS only. Both were named on every use case.
- Each of the three has a test that fails on the previous code.

**Licences, and data the repository generates** (8c8dea3).
- The owner's choice: the rows the repository's generator writes and the weights fitted on them are
  released under its Apache-2.0. The registry, each telecom file and the `qsh-telecom-qml-ids` card
  (`license: apache-2.0`) say so.
- The ten evaluation samples the Hub repos redistribute now carry `licence`, `licence_url`,
  `attribution` and `modifications`, which CC BY 4.0, CC BY 3.0 IGO and CDLA-Sharing-1.0 each ask for
  when their data is shared. The generator's single writer adds them from the registry; the committed
  samples were stamped through the same function, and two samples rebuilt from source match the
  stamp byte for byte. DATA_LICENSES.md section 2c now says where each file carries what its licence
  asks, instead of listing it as missing.
- PaySim's credit line was empty although its rows ship under CC BY-SA 4.0. The attribution gate read
  only the datasets attached to a model, and PaySim is attached to none; it now reads every dataset in
  the registry, and it failed on PaySim before the credit was added. The PaySim TSV header and the
  medical and finance QCNN weights carry their licence's link and their corpus's credit.
- ISO/IEC 28033-3 (the CKKS part) is at its FDIS ballot, stage 50.20, read at iso.org on 2026-11-01;
  the documents said 50.00, read on 2026-08-10.

**Federated masks from a key agreed per pair of clients** (3730277), the owner's decision, in both
tiers. Each client draws an X25519 key pair per run; the pair i < j derives
`seed_ij = HKDF-SHA256(X25519 secret, salt "qsh/secagg/salt/v1", info "qsh/secagg/pair/v1" ||
u32be(i) || u32be(j))`, 32 bytes, and the round-r mask is SHAKE-256 over the seed, the label
`qsh/secagg/mask/v1` and u32be(r), read as little-endian 32-bit words; client i adds it for j > i
and subtracts it for j < i (Bonawitz et al., ACM CCS 2017, doi:10.1145/3133956.3133982; Protocol 3
of arXiv:1611.04482). SHAKE-256 expands the seed per round because HKDF-SHA256 stops at 8,160 bytes
(RFC 5869 section 2.3), short of the Python models' parameter vectors. The aggregator receives only
the public keys and the masked updates; the PQC session key seeds no mask. Until then the browser
derived every mask from the session key, which the aggregator holds, and Python's default pair keys
were `sha256("pair-i-j")`, a public constant.
- Not implemented, and stated wherever the masks are described: double masking and Shamir-shared
  secrets for dropouts (a dropped client breaks the round), malicious security, and authentication
  of the public keys (an aggregator that substitutes keys is out of scope). The browser's clients
  are notional parties in one tab, Python's in one process, and Python adds the masks as float64
  reals in [-1, 1), which hide an update only partially; a fixed-point ring there would change the
  full deployment's federated numbers and is not made.
- Byte-identical across the languages for fixed keys (`tests/test_r84_pairwise_masks.py`, 27 tests,
  all failing on the base). `check:qfl` recomputes every seed and mask with node's own OpenSSL, shows
  that two session keys leave the shares unchanged and that replacing one client's key pair moves
  exactly the seeds of its pairs, and fails on each of six seeded defects. The browser's federated
  figures are unchanged, as exact ring cancellation requires.
- Key agreement per run, 4 clients: node warm median 11.2 ms (first call about 32 ms), Python warm
  median 0.39 ms (first 4.3 ms); measured on the development machine, not in a browser.

**The PSI is an OPRF PSI in both tiers** (d3e9d2b), the owner's decision. It was HMAC-SHA256 of both
banks' lists under the one session key both banks held, so over the demo's ID space either bank
could hash every candidate and read the other's list. It is now a semi-honest DH-OPRF PSI on RFC
9497's OPRF, mode 0x00, suite ristretto255-SHA512: Bank B draws a fresh key per run, Bank A blinds
its IDs, Bank B blind-evaluates them and sends its own PRF outputs shuffled, and Bank A intersects.
Bank A learns the intersection and $`\lvert B \rvert`$; Bank B learns $`\lvert A \rvert`$.
- The browser runs `@noble/curves`' `ristretto255_oprf` (`web/src/lib/oprfPsi.ts`). Python, which had
  no library for it and may not install one, runs `src/qsh/qsmpc/oprf.py` (RFC 9496's ristretto255,
  RFC 9380's expand_message_xmd and hash_to_ristretto255, RFC 9497's OPRF) and `src/qsh/qsmpc/psi.py`.
  Both reproduce RFC 9497 Appendix A.1.1; Python reproduces RFC 9496 Appendix A and RFC 9380 Appendix
  K.3; the tiers give byte-identical blinded elements, evaluations and outputs for the same key,
  blinds and inputs (`tests/test_r84_oprf_psi.py`, 34 tests, each failing at f5f1fce).
- The three messages are sealed with AES-256-GCM under two HKDF-SHA256 keys of the PQC session key:
  the session key keeps the transcript from third parties, including one who records it and attacks
  ristretto255 later with a quantum computer, and hides nothing between the banks. So the PSI is the
  one reader of the session key, and the canvas's key bus runs to it alone.
- Not malicious-secure, not verifiable (mode 0x00), not post-quantum (RFC 9497 section 7.2.1); the
  Python group arithmetic is not constant-time (section 7.4). Both banks are notional parties in one
  tab or one process.
- Metrics: `psi_intersection_size` (unchanged), `psi_set_size_a`, `psi_set_size_b`,
  `psi_blind_evaluations` and `psi_protocol`; `psi_set_size` is retired. Cost: about 1.0 s for the
  browser's finance stage ($`260 \times 260`$, measured in node; the keyed hash took 18 ms), 9.6 s at the
  2000-per-party cap, and 1.3 s in Python for the finance use case's sets ($`312 \times 292`$).
  `private_set_intersection`, `multiparty_psi` and `keyedHashPSI` are removed.

**All 11 Hub repos republished and re-pinned** (069498c), with the owner's approval and public as
before. Each commit changes the card and, for the ten repos that ship one, the evaluation sample;
weights are unchanged. After the push the files each commit changed were listed from the Hub's tree
at the old and new revisions and are exactly those, every pinned card and sample hashes to the local
file, and all 11 repos are public: `finance_aml.gbm` 8e5cc9c, `finance_aml.student` ee29b5e,
`medical_fl.resnet18` 5bb4e4f, `medical_fl.resnet50` fba434b, `medical_fl.student` e8cea12,
`satellite_comms.telemanom` 6121a99, `satellite_comms.student` d09836d (card only),
`satellite_comms.opssat` 48ef9a3, `satellite_comms.opssat_student` cdbc779, `telecom_ids.qml` c8de778,
`telecom_ids.nidd` 6da6df7.

**The deploy and the walk** (2026-11-01). The branch was deployed at 1eda497 (bundle
`index-OiaRYnoZ.js`) and, after CI's layout scan failed, at 512dcee (bundle `index-pqesj90l.js`), and
walked in Chrome 152.
- CI's layout scan: on the telecom page the held-out rows' five-character ticks (0.075, 0.225)
  overlapped the rotated title of both plane charts in the runners' DejaVu Sans, while the local scan,
  in Noto, had passed. Reproduced locally under DejaVu; the two charts' y-axes are now 72 px (512dcee),
  the scan passes on all 13 views in both fonts, and on the live page the ticks clear the title by
  7.8 px.
- Finance: at the default intensity pair 5,214,327 bits on $`5.33 \times 10^{9}`$ pulses, and at the second pair
  4,977,636 on $`5.2467 \times 10^{9}`$, with 0.399 / 0.098 in the metrics. The PSI reports RFC 9497's OPRF, 60 shared
  accounts over $`260 \times 260`$ with 260 blind evaluations, and its log says what each bank learns. The masks
  come from 6 X25519-agreed pair seeds (key agreement 4.4 ms). CKKS agrees on every row at 4.138 ms per
  rotation, and the SHAP panel says its bars explain the reported class; with the trained QCNN selected
  (4 qubits) it shows the QCNN warning instead.
- Telecom: the distance chart's caption follows the intensity selector, and at the second pair
  OptiQKD's default rate is the run's own (0.001559).
- Medical: the student's dense layers take 12 rotations (36.62 ms of rotation, 53.94 ms for the
  stage) and the whole student 28 in 124.85 ms; the three models load at their new pins, and the
  ResNet-18 runs on the 1.31.1 runtime in 11.62 ms and predicts the true class.
- Genomics: 183 variants, the cut at the 90th percentile (22.06), the person's decrypted score within
  $`1.5 \times 10^{-9}`$ of plaintext, 3 of 30 flagged both ways, 8 rotations at 3.08 ms each.
- Satellite: the default pass 139,251 bits; Liao's pass 226,072 on one basis and 450,923 on both
  (+49.8% against 300,939); Khmelev's session 435,095 and 868,462 against 310,400.
- Overview, Use cases, Orchestration, Value and Validations carry no keyed-hash, PGS000004 or SMAP/MSL
  text; the Validations checks run without a console error (BB84: QBER 0.0098, 5,214,327 bits).
- The signed record's `fhe` and `mpc` fields are not displayed on the page; they are checked in node
  (`tests/test_r84_signed_record_names_what_ran.py`).

**JupyterLite, marimo and pyvista-wasm, re-checked** (2026-11-01, the Round 55 decision's four
reopening conditions). The first still fails: Pyodide 314.0.7 (2026-09-14) ships 357 packages and
none of `tenseal`, `openfhe`, `seal`, `concrete-ml`, `onnxruntime` or `onnx` (its `pyodide-lock.json`),
and on PyPI none of TenSEAL 0.3.18, OpenFHE 1.6.1, concrete-ml 1.9.0 or onnxruntime 1.31.1 has ever
published an emscripten or Pyodide wheel. marimo's offline issue #575 is still open (last updated
2026-09-30); pyvista-wasm is at 0.16.0 (2026-10-24), and this project still has no three-dimensional
data. Declined as before. **Corrected in Round 86:** the open issue was read as a missing feature, and it is not
the test. marimo 0.25.0 (2026-09-23) exports with `marimo export html-wasm --offline`, so marimo's own (fifth)
condition is met, as the private checklist had recorded since 2026-10-30; the notebook stays declined on the first.


## Round 85 - every selection walked in one tab, two memory leaks, and the owner's decisions (2026-11-01)

**Status.** Branch `round85-pairwise-walk`, cut from `main` at 6bb8657 (the merge of #81). The
deploy, the walk on the deployed branch and the merge are recorded at the end of this section.

**The owner's request and decisions, 2026-11-01.**
- Walk every page again with selections other than the defaults, every option and every pair of
  options, looking at the theory, numbers, licences, figures, metrics, logs and downloads: finance's
  inference verification had been seen failing, on the run monitor, the model card, the Validations
  page and another selection.
- The Python OPRF on libsodium. PyNaCl, the first choice, exposes none of libsodium's ristretto255
  functions (1.6.2), so the owner chose pysodium with the system libsodium; the pure-Python code stays
  as the fallback and the cross-check.
- The Python secure aggregation on the browser's exact fixed-point ring.
- On the use-case diagrams, a step that does not deliver by design says what happened.
- The 8,192-point charts drawn on a canvas, every point kept.

**How the walk was run.** For each use case, a greedy all-pairs set of rows over every select and the
OptiQKD checkbox, counting a pair only where both settings act (a QKD setting under PQC-only, or a
finite-key setting under E91, acts on nothing): finance 22 rows, medical 26, genomics 22, telecom 21,
satellite 38. A driver in the page sets each control as a visitor's change does, presses Start, waits
for the run to end, and records its state, every log line that names a failure, the metrics, the
diagram's marks, the verification badge, the signature and the console. It ran on the live `main`
and on local builds in headless Chrome 152 over the DevTools protocol, which can also pause a page
that stops answering.

**The finance page stopped responding after about a dozen runs in one tab.** In a desktop Chrome the
walk's twelfth run froze the tab, and the tab had to be closed. Headless Chrome froze at the
fourteenth run of the same walk, and again at the fourteenth of a walk that pressed Start with
nothing else changed; its renderer was past 5 GB. Every run before that passed, so no walk that ran
each combination on a fresh page could have seen it.
- Cause one, CKKS: `clientFHE.ts` freed the SEAL objects of the dense layer and of the masked
  decryption and of nothing else. The held-out batch (64 ciphertexts for finance's 8,192 rows), the
  single-row linear layer and the convolution left every input, weight, product and rotation in the
  WebAssembly heap, which the JavaScript collector does not see and which does not shrink. Measured in
  node with the collector forced between runs, the heap grew from 431 MB after the first finance run
  to 2,097 MB after the sixth, about 330 MB a run; telecom 70 MB a run, genomics 20, medical 5. A
  32-bit WebAssembly heap cannot pass 4 GiB. Fixed with one scope per computation that frees each
  spent rotation and accumulator at once and the rest in a `finally`: the heap now stays near 60 MB
  run after run on all four (`tests/test_r85_ckks_frees_its_wasm_heap.py`, which fails on the base
  commit with 718, 151 and 44 MB of growth between runs two and four).
- Cause two, ONNX: `onnxInference.ts` kept one session and replaced it on every change of model
  without `release()`, and every run re-scores each published model of its use case, so each run
  opened them all again. With the CKKS leak gone the medical page still grew by about 130 MB a run in
  headless Chrome (1,363 MB at its fifth run, 2,395 MB at its thirteenth). Sessions are now kept by
  model and backend, with the ORT build that opened them, and reused: three finance runs open two
  sessions where the base opened six (`tests/test_r85_onnx_sessions_open_once.py`, with a stand-in
  runtime that counts them), and the medical page held 0.9 to 1.4 GB over sixteen runs. Each caller
  now reads the session it opened rather than a shared slot another load could repoint between its
  awaits.
- After both fixes, the walk that froze ran to its end on a local build: finance 22 of 22 rows with
  verification PASS, medical 26 of 26, genomics 22 of 22, telecom 21 of 21, satellite 38 of 38, and
  no console error on any page. Sixteen default runs of finance and of medical finished as well.

**What else the walk found.**
- The satellite selector offered its CKKS student, which publishes no evaluation sample by design,
  so selecting it always ended in "did NOT run" and a failed status (8 of 38 rows). The option is now
  disabled, with the reason the Models panel already gave.
- The diagram badged the satellite's QSDC "failed", in red, on 33 of 38 combinations, every one a link
  budget the model says cannot carry it, and a QKD step with a zero finite key the same way (3 of 38,
  all with the seconds block and Hoeffding's bound). By the owner's choice the badge now reads
  "withheld" and "no key"; a real error keeps "failed" (`check_use_case_canvas.mjs`, check 9).
- Three charts drew all 8,192 held-out rows as SVG: 49,300 of the finance page's 52,700 elements
  after one run. They are drawn on one canvas each now, every point at the place recharts' scales put
  it and in the shape recharts drew (d3-shape's symbols at its default area, compared path for path
  in `tests/test_r85_canvas_marks.py`). In headless Chrome the page holds 3,576 elements after a run,
  the axis ticks and legends are identical to the live page's, and the readout under each chart still
  reads the point under the pointer, now with its series.
- Headless Chrome offers no hardware adapter, so the page disables its WebGPU option there; WebGPU is
  walked in a desktop Chrome on the deployed branch (below).

**The Python constructions, hardened.**
- The OPRF the full deployment's PSI uses runs on libsodium's ristretto255 through pysodium 0.7.19
  (BSD, 2026-10-17) and the system libsodium 1.0.18. Every operation on a secret is libsodium's, and
  secret scalars stay byte strings, checked by reducing them and comparing in constant time. Both
  backends reproduce RFC 9497's ristretto255-SHA512 vectors and agree on random keys, blinds and
  inputs; the run reports which ran (`psi_oprf_backend`). The API image installs `libsodium23`, and CI
  and `scripts/ci_local.sh` set `QSH_REQUIRE_LIBSODIUM=1`, so a missing library fails the tests
  rather than skipping them (`tests/test_r85_oprf_on_libsodium.py`).
- Python's secure aggregation masks in the browser's ring: each weighted update quantised to $`2^{-20}`$,
  rounded as JavaScript rounds, and masked modulo $`2^{32}`$. Its shares are the browser's to the bit for
  the same keys, updates and rounds, and the aggregate is exactly the sum of the quantised updates
  (`tests/test_r85_secagg_exact_ring.py`); until now the masks were reals in float64 that cancelled
  only to rounding.

**Open, carried.**
- This machine's virtual environment runs liboqs 0.14.0 under liboqs-python 0.16.0.2 (a warning at
  import); the API image builds liboqs 0.16.0, the version the binding expects. **Resolved** (read on
  2026-11-23): the environment runs liboqs 0.16.0 under liboqs-python 0.16.0.2, as a later round's versions record.
- GitHub still serves the PDFs removed on 2026-10-31 through the pull-request refs, which only GitHub
  Support can drop. **Resolved on 2026-11-02**: this repository was created again without them (Round 86,
  "The history, rewritten"), and the repository that holds those refs is private.

**The research sweep of 2026-11-01, applied in this round by the owner's choice.** A sweep of
post-August-2026 advisories, releases, standards and papers (each finding checked at its primary
source) found nothing that reaches the public demo, which runs in the visitor's browser, and these
for the full deployment, all now applied:
- `qsh.mcp.fs_interop` ran `npx -y @modelcontextprotocol/server-filesystem` with no version, so it ran
  npm's `latest`; 2.0.0 and 2.1.0 (2026-10-19 and 2026-10-28) declare Node 24 or newer, and the API
  image's Debian Node is 20. It is pinned to 1.0.0, which declares no engine and resolves its SDK
  (`@modelcontextprotocol/sdk ^1.31.0`) to 1.32.2, past the SDK's October advisories; the slow interop
  test passes against it.
- Floors raised to the fixed releases: websockets 17.4 (GHSA-6m5v-9gmr-5665, 2026-10-30, unbounded
  buffering of empty continuation frames, reachable on `/api/ws`), pydantic 2.14.2 (four advisories of
  2026-10-29), the MCP Python SDK 2.2.0 (GHSA-rwrf-2pqf-9j8j and three more), python-multipart 0.0.31,
  cryptography 50.0.2 (fixes of 2026-08-03 in code paths this repository does not call), onnx 1.23.0
  (GHSA-xrch-8vh7-h656 and four more of 2026-10-20) and onnxruntime 1.28.3 (memory-safety fixes,
  release notes of 2026-10-02). `tests/test_r85_dependency_floors.py` holds each floor in each file
  that declares it.
- This machine's virtual environment was brought up to the same releases, with certifi, pillow,
  urllib3, PyJWT, aiohttp, fsspec, httpx2, filelock, multidict, opentelemetry-api and setuptools,
  each of which carried an advisory as installed; fsspec stops at 2026.6.0, the fixed release, because
  `datasets` caps it there, and the unused `flwr` that capped cryptography below 47 was removed.
- `@noble/post-quantum` 0.7.1 with `@noble/curves`, `@noble/hashes` and `@noble/ciphers` at the 2.4.0
  it depends on, one copy of each in the bundle (hardening releases of 2026-08-27, no advisory);
  `check:pqc` still rejects all 2,595 malformed encapsulation keys, and `check:combiner` and
  `check:qfl` pass.
- OpenFHE stays below 1.6, and its pin now says never 1.6.0 when the cap lifts: issue #1364 (closed
  2026-10-06) returns wrong values from a single-iteration uniform-ternary bootstrap at this
  repository's settings once its depth reaches 25, and 1.6.1 (2026-10-09) fixes it.
- The threat model gains the CKKS reaction attack (ePrint 2026/2490): a malicious evaluator that holds
  the public coefficient-to-slot keys and sees whether the client accepted a result recovers a ternary
  secret key, and noise flooding does not close it. The rule that follows: the client never tells the
  evaluator whether a decryption decoded. It also notes that the server tier sizes its flood from the
  measured error, which ePrint 2026/2575 would call heuristic.
- Checked and needing nothing: CVE-2025-69277 never reaches libsodium 1.0.18's ristretto255 functions
  (they decode through `ristretto255_frombytes`, which does not call the patched subgroup check);
  pysodium 0.7.19, liboqs-python and onnxruntime-web are current; IKEv2's ML-KEM draft is still in the
  RFC Editor's queue; no ETSI QKD deliverable and no RFC 9497 or 9496 erratum appeared in the window.
- Not done here: this machine's system libsodium is 1.0.18-8.el9, and EPEL ships 1.0.18-9.el9 with the
  CVE fix, which needs an administrator; the API image's Node 20 is past its upstream end of life,
  still patched by Debian.

**The deploy and the walk (2026-11-01).** The branch was deployed at fa957e9 and walked; the
walk's one finding, below, was fixed and deployed at 9bc737e (bundle `index-jM5MgPnW.js`).
- In a desktop Chrome 152 with a hardware GPU, the 22 finance rows that froze the base at its twelfth
  run all finished in one tab in 159 s, each with verification PASS and no console error, the JS heap
  at 36 MB at the end; runs took about 6 s against 10 to 13 s on the base, as the sessions are reused.
  The page held 3,270 elements after a run, and a hover on the agreement scatter read "agrees
  (circle): plaintext -15.685578, encrypted -15.685578" into the line under it.
- WebGPU on the medical page: ResNet-18, ResNet-50 and the student each ran on `onnx-webgpu` with
  verification PASS (187.29 ms for the first ResNet-18 row, 49.3 ms for the second, once its session
  was kept). Finance's two models are tree ensembles in the `ai.onnx.ml` domain, which the WebGPU build
  does not register, so they run on WASM when WebGPU is selected, as the loader's comment says.
- The walk's finding: ONNX Runtime printed two node-placement warnings per WebGPU session through
  `console.error`, red in the console, about a placement the backend selector already states.
  Sessions are created logging errors only now (`logSeverityLevel: 3`, asserted in
  `tests/test_r85_onnx_sessions_open_once.py`); on 9bc737e the same medical run printed none.
- Satellite: the CKKS student reads "(no sample, by design)" and cannot be selected, and a default run
  badges QSDC "withheld". Validations: ML-KEM, ML-DSA, the handshake, BB84 at intercept fractions 0,
  0.3, 0.6 and 1 (QBER 0.0098 with 5,214,327 bits, then 0.0831 with no key, 0.1564 flagged, 0.2543),
  the agent call (authenticated, the tampered message rejected), the ACVP cases (10 of 10), the
  WireGuard handshake and the key schedule, with no console error. Overview, Introduction & Value and
  Use Cases loaded without one; the E2E page ran all six of its use cases one after another in one tab,
  each to `done`, and its Stage order tab opened.
- Headless Chrome on the deployed branch: the all-pairs rows of every use case (finance 22, medical 26,
  genomics 22, telecom 21, satellite 38) and sixteen default finance runs in one tab, all to `done`,
  verification PASS wherever a model is published, no console error.
- In the app's own browser (no hardware adapter, so WASM): Transformers.js ran distilGPT-2 in 12,524 ms
  and Qwen2.5-0.5B-Instruct in 27,554 ms on onnxruntime-web 1.31.1, each with its signed MCP envelope
  verified and the tampered copy rejected, distilGPT-2 again with the Toeplitz combiner in 1,392 ms
  from its cache, and then a finance run on the same runtime with verification PASS.
- The README's eleven screenshots were taken again from the deployed branch
  (`web/scripts/capture_screenshots.mjs`).
- After the sweep's changes the branch was deployed again at df0ed5c (bundle `index-BLagNaUw.js`,
  noble 0.7.1 and 2.4.0). In desktop Chrome the Validations checks all passed on it (ML-KEM agreement,
  the ACVP cases 10 of 10, the WireGuard handshake with the mismatched PSK rejected, the key schedule,
  the agent call with the tampered message rejected) and a finance run gave the same PSI as before (60
  shared accounts over $`260 \times 260`$, 260 blind evaluations), masks from 6 X25519 pair seeds and a verified
  ML-DSA-65 signature, with no console error; headless, all 129 all-pairs rows finished again with
  verification PASS wherever a model is published and no console error.


## Round 86 - release 0.85.0, the technical report made private, and a summary of the gates (2026-11-02)

**Status.** Branch `round86-release-0.85.0`, cut from `main` at 7d48df6 (the merge of #82). This is
the round's first change; the full page audit, the private-inference review, the documents and the
carried items follow in later pull requests of the same round.

**Round 85, closed.** PR #82 was merged on 2026-11-01 at 7d48df6, after CI concluded success on its
head (1aa1e10, both workflows) and `scripts/ci_local.sh` passed all 18 gates; CI passed on the merge
commit as well. The demo host was returned to `main` and rebuilt, and served `index-BLagNaUw.js`, the
bundle of the branch's last deploy, and the walk of the deployed `main` passed.

**The owner's decisions, 2026-11-02.**
- The order of work: the version and release tag first, then the full page audit, the
  private-inference review, the documents and MathJax, and the carried items. The repository stays
  public.
- The release: version 0.85.0, the round number, published as a tag with release notes only and no
  assets, so the notes and the source archives GitHub generates. The technical report and the
  container images are not published. A small pull request first, then the tag on its merge commit,
  and no tags backfilled for earlier rounds.
- The technical report leaves the tree from now on, and its history in this repository stays: no
  rewrite. It is kept in a private GitHub repository. Reversed the same day: see "The history, rewritten" below.
- A summary of the verification gates, kept privately beside the report: an English PDF from LaTeX,
  at most six pages, body text 10.5 pt or larger, page numbers, no table or heading broken across a
  page, tight margins, and a local gate that fails above six pages.
- The Dockerfiles stay public, and no image is published.
- Later in this round: the API image moves to Node.js 24 LTS with the MCP filesystem server's 2.x
  line and its interop test run inside the image; the published models are reviewed before any
  retraining is proposed.

**The report, out of the tree.** The 14 files under `report/` are no longer tracked. Their history,
113 commits, went to the private repository with them: split on a scratch clone with
`git filter-branch --subdirectory-filter report`, checked to give the same tree (0414d25) as `report/`
on `main`, and checked to carry one author and no trailer before it was pushed. The private checkout
sits beside this repository and never inside it: git treats an ignored file as expendable, so a
checkout nested in `report/` would be overwritten or deleted whenever a commit that still tracks
`report/` is checked out or pulled, the hazard `.gitignore` already records for the checklist.
- The report has to leave the tree before the tag. GitHub's source archive of a tag is the tagged
  tree, so a report still tracked at the tagged commit would be published inside the archive.
- `make check-secrets` now fails on any tracked report or summary file. Its dropped-PDF rule,
  written for the third-party PDFs removed from the history on 2026-10-31, failed on this move, since
  the report's four PDFs are in the history and no longer in the tree. They are exempt by name, one
  path at a time, so the exception covers no other PDF (`tests/test_r86_the_report_stays_out.py`,
  seeded both ways in a throwaway repository with history).
- The tests that read the report moved with it: four files whole, and the report's half of eight
  more. Each public half stays here. Where a public test owns a list that the report's copy must also
  satisfy (the retired PSI wording, the genomics flowchart's nodes, the AI Act rule), the list is now
  module-level and the report's tests load it from the public file rather than copy it.
- README, `docs/deployment.md` and `docs/findings.md` no longer point into `report/`. The README's
  verification-environment diagram drops its `make report` node and names "register and log" as the
  records; the report's own copy of the figure changed with it. The Makefile has no `report` target.

**The version, written once.** It was 0.1.0 in five places that nothing held together. It is now
0.85.0 in `qsh.__version__` alone: `pyproject.toml` reads it as a dynamic version, `api/main.py`
reports it in the OpenAPI document and at `/api/health`, and `web/package.json` and both version
fields of its lockfile are compared with it (`tests/test_r86_the_version_has_one_source.py`). The Rust
crates keep their own versions, being internal and unpublished.

**The summary of the gates.** Written in the private repository beside the report: four pages, its
gate tables generated from `scripts/ci_local.sh` and `.github/workflows/`, and a layout gate that
reads the built PDF. The gate's findings while the document was written: `\input` of table rows inside
a `tabular` fails, as the report's README records, so the generator writes whole tables; microtype's
font expansion scales glyphs through the text matrix, which left the size reading impure, so
expansion is off; and `[H]` tables left most of two pages blank, so the tables float to the tops of
pages instead, which still never splits one.

**The release, done (2026-11-02).** PR #83 merged at 4780191 after CI concluded success on its head
(ac7702b, three runs) and on the merge commit (two runs). The annotated tag `v0.85.0` points at the
merge commit, and the GitHub release carries the approved notes and no assets. The tag's source archive,
read in the scratchpad with `gh api`, holds 747 entries, no `report/`, no report or summary source or
PDF and version 0.85.0; its seven PDFs are the reference papers `DATA_LICENSES.md` records as CC0 1.0
or CC BY 4.0. The demo host was returned to `main` at 4780191 and serves `index-BLagNaUw.js`, the bundle
Round 85 walked, since the version and the comments this change edited do not reach the build.
`scripts/wait_for_ci.sh` waited out its deadline on #83 when given a short sha, which matches no run's
full `headSha`; it expands the sha now (`tests/test_r86_wait_for_ci_expands_a_short_sha.py`).

**The audit of the deployed pages (2026-11-02), by the owner's order.** Every route of the deployed main,
in headless Chrome at Lighthouse's desktop ($`1350 \times 940`$) and mobile ($`412 \times 823`$) sizes, before and after a
default run on every use-case page. No console error on any route; every image, button, link and control
has a name; links in running text are underlined.
- Seven of the ten open accessibility rows (`UX36` to `UX45`) had passed for rounds while the checklist
  still said they failed: the sidebar label is 6.95:1, inline links are underlined, the model cards'
  tables have header cells, no chart mark floods the accessibility tree, the CSV keeps every column, the
  disabled download says why, and a run opens no WebGL context.
- Chart tick text failed contrast on every verification chart, up to 84 labels a page: the shared tick
  style set `stroke`, which outlines each glyph and leaves recharts' default #666 fill inside it, 2.96:1
  on the panel. Filled #8a94a6 it is 5.6:1. Legend labels inherited their series colour ("true class 0
  (solid)", 4.09:1), and the provenance badge's caret and separator were dimmed to 3.0:1 and 4.0:1.
- Fifteen key-value tables had no header cell, among them the Metrics panel, Validations' five and the
  posture table; one row of alternating labels and values had none that could fit. Each key column is
  a row header now, the strip is a description list, the multi-class confusion table has column headers,
  and the empty Metrics panel is a sentence.
- The layout shifted 0.19 to 0.32 while loading at desktop width, and 0 at mobile: the crypto selects
  painted empty and filled in an effect after the first paint, re-wrapping the controls card, and the
  loading placeholder's top margin collapsed into the body, which jumped when the app replaced it (0.099
  on most pages). The selects are filled on the first render, and the placeholder uses padding.
- The Value page cited NIST, EO 14412, CNSA 2.0 and the AI Act as text only (`UX42`). Each regulatory-
  clock row now links its primary sources, each URL fetched and resolved on 2026-11-02; NSA's media
  server refuses scripts, so the CNSA 2.0 FAQ link is the one NSA's own resources page gives.
- The page scan (`web/scripts/check_text_overlap.mjs`) now measures text contrast, header cells and the
  load's layout shift on every page after a run, in CI and in both local fonts: 281 findings on the
  deployed base, none on this branch's local build. `tests/test_r86_page_audit_fixes.py` holds each cause
  at its source, including the tables that appear only after an agent run.
- On the deployed branch (57ed9e6, bundle `index-6BFyYwDR.js`): the page scan passes in this machine's
  font and in DejaVu Sans; the audit reads a layout shift of 0 on every route at both sizes, no contrast
  failure, no table without a header cell, no unnamed element and no console error, before and after a
  run on every use-case page; `/value` carries 26 outbound links. The README's eleven screenshots were
  taken again from it, and five changed.

**The private-inference review (2026-11-02), by the owner's order.** A read-only review of both tiers,
run from a scratchpad against 85e12a7: a Python twin of `clientFHE.ts` on TenSEAL's SEAL, a node harness
on the repository's own `clientFHE.ts` and node-seal 7.0.0, and slot dumps on the server. The owner chose
to fix every confirmed finding, to record SEAL's gap and upgrade on release, and to plan a CKKS-friendly
student rather than retrain. Branch `round86-private-inference`, from `main` at 6ea7807.
- **PI-1, the full deployment's reported class came from an unmasked decryption.** The linear model's
  logits were read from the whole decrypted rotate-and-sum, bias added in the clear, so slots 1 onward
  held its partial sums, and slot $`k`$ minus slot $`k + 1`$ is $`x_k w_k`$: a key holder who knows x reads the
  weight row off one query. Round 84 masked the same leak in the hybrid's dense layer and convolution;
  `encrypted_linear_inference`, which the private-inference stage, the satellite telemetry check, the
  two-party demo and `run_classical` call, was the twin it did not reach, while the threat model said
  every slot the key holder decodes is masked. Each logit now goes through `masked_decrypt`: the bias
  enters slot 0 under encryption and every other slot an independent $`2^{30}`$ mask. The logit's error
  barely moves: over 200 queries a median of $`6.3 \times 10^{-7}`$ masked against $`5.4 \times 10^{-7}`$ unmasked, at most $`1.2 \times 10^{-6}`$
  against $`1.1 \times 10^{-6}`$, since the dot product's rescale dominates it. Decoding every slot with the key holder's own key, no linear combination of the
  other slots predicts any product over 240 queries, and the same detector recovers the products
  exactly from the unmasked reference path. It runs on OpenFHE too. An AST scan names every server CKKS
  decryption: the masked one and three exceptions, each with its reason (the two documented
  plaintext fallbacks, and genomics' panel check, whose other slots hold products of the published
  PGS weights).
- **PI-3, non-finite values.** A NaN feature encoded to a silently wrong logit that no precision check
  flagged (each compared with `>= 1`, which NaN fails), and $`\pm\infty`$ trapped node-seal's WASM and left
  the instance unusable. Every encode in `clientFHE.ts` now refuses a non-finite value or scale by name,
  and the checks read `!(err < 1)`. Measured in node, seeded: without the check a NaN feature decrypted
  to the bias, and Infinity raised "memory access out of bounds".
- **PI-4, the garbled-circuit argmax's step.** Logits were quantised in steps of $`1/64`$ over $`\pm 8`$, so a
  closer pair tied and went to the lower index, and the self-test `mpc_matches_clear` shared the
  quantisation. The step is $`2^{-20}`$ over $`\pm 512`$ now (at most $`2^{30}`$, so the u32 comparison is unchanged),
  and `mpc_matches_float_argmax` compares with the float argmax. No shipped row flipped at the old
  step, by luck rather than design: the closest pair, a PaySim row's logits 0.0071 apart, tied there
  and went to the lower index, which was its class.
- **PI-5, the browser's flood.** It was added as a plaintext, so the decrypted ciphertext carried no
  fresh encryption randomness. It is encrypted under the public key and added, as the server's masks
  are.
- **PI-6, PI-10, PI-11, PI-12, what a page says.** The genomics log said the other slots hold readable
  partial sums, which has been false since Round 84's output mask. The medical CNN's metric and log
  say its encrypted input is the page's tabular row tiled to fill the image, so its class is not a
  diagnosis. The two-party demo's phase is "Placeholder linear score (plaintext)" in the browser and
  "CKKS timing on a random model (single party)" on the server; both read "Private inference". The
  agreement rates print to four places (at two, up to 40 disagreeing rows of 8,192 printed 1.00), and
  the held-out accuracy carries its majority baseline (finance's 0.9695 sat beside a 0.98 majority).
- **PI-7, PI-8, PI-9, the documents.** The server's flood is a fixed $`2^{30}`$ whose margin over the
  measured error is reported, not a flood sized from that error. The two tiers' ct/pt count different
  bytes: TenSEAL's `serialize()` compresses (about 334,000 bytes), and the browser counts node-seal's
  uncompressed 393,329. The reaction attack of ePrint 2026/2490 is scoped to any evaluator holding a
  full rotation key set, which TenSEAL's default `generate_galois_keys()` gives, and "flooding does not
  close it" is marked as this project's reading: the abstract does not discuss flooding.
- **PI-15, four FHE config fields nothing read**, `backend`, `max_level` (12, where the chain allows two
  rescales), `use_gpu` and `use_bootstrap`, are removed. The review named two; the other two were the
  same defect beside them.
- **PI-17.** A rejected CKKS init was cached, so one transient wasm-load failure disabled CKKS for the
  life of the tab. It is retried now; in node, a loader that fails once is followed by a run that
  succeeds.
- **PI-2, SEAL, recorded and watched.** The browser runs node-seal 7.0.0 (SEAL 4.1.2) and this
  environment TenSEAL 0.3.16 (SEAL 4.1.1); TenSEAL 0.3.17 and 0.3.18 bundle SEAL 4.3.3, and none bundles
  4.4.0 or later. node-seal's main branch moved to SEAL 4.7.2 on 2026-10-31 (PR #168, 7.1.0 in its
  changelog), and npm still served 7.0.0 on 2026-11-02. Neither tier deserializes a SEAL object it did
  not create. `scripts/audit_deps.sh seal`, a new daily job in the audit workflow, fails once npm's
  newest node-seal is not the locked one.
- `tests/test_r86_private_inference_review.py` holds each of these, and
  `tests/test_secret_sharing_masks_come_from_the_csprng.py` reconstructs the new quantisation.

- **On the deployed branch** (ffa236b, bundle `index-DvhB42OF.js`), a default run on each CKKS page in
  headless Chrome at $`1350 \times 940`$, no console error on any. Finance: accuracy 0.9695 beside its majority
  baseline 0.98, over 8,192 rows. Medical: `fhe_student_input` and "not a diagnosis" beside the CNN's
  class. Genomics: the log reads "zeroed by the output mask and flooded". Telecom: the chart's caption
  ends "always calling the most common class would score 12.5%". `mpc_matches_float_argmax` read 1 on
  every page that runs the argmax. Two fixes cannot be seen on a page: PI-1 is in the full deployment,
  which the public demo does not run, and both tiers' two-party demos are served only at
  `/api/alice-bob` (the browser twin has no caller but its test). Their tests hold them.

**Open, carried (the review's).**
- Informational, and closed in the documents change below by the owner's choice: PI-13 (the browser
  flood's per-slot bound), PI-14 (the imaginary parts shown on TenSEAL's SEAL only) and PI-16 (the
  models' records carry no clean commit).
- The node-seal and TenSEAL upgrades, on release (above).
- A CKKS-friendly student, planned and not started (`docs/findings.md`, "Concerns & recommendations").
  **Since:** its medical half shipped on 2026-11-19 as `medical_fl.square_student` (#67); the finance half had no
  candidate until F7b's square network, which replaced `finance_aml.student` on the finance page on 2026-11-25
  (`docs/findings.md`; `docs/measurements/finance-square-student-page-2026-11-25.json`).

**The history, rewritten (2026-11-02), by the owner's decision.** The report's earlier versions were still
retrievable from this repository's public history, by an old commit's raw URL, although the tree no
longer held them. The owner reversed "its history stays" and chose a fresh repository over a rewrite in
place, which would have depended on GitHub Support to drop the pull-request refs.
- PR #85 merged first, as f578dc3. The repository was then made private, and the report's raw URLs at
  old commits returned 404 unauthenticated. A mirror of every ref (6 branches, 85 pull-request heads, the
  tag) and a bundle of it are kept outside every repository, with the old-to-new commit map.
- That repository was renamed and stays private, as the archive of the full history: PRs #1 to #85,
  their CI logs and the report's history. Its Actions are disabled, since a private repository's runs
  draw on the organisation's included minutes.
- This repository was created again under the same name, from a fresh clone rewritten with
  git-filter-repo 2.47.0 (`--invert-paths --path report/`). It has 676 commits where there were 691,
  because the 15 that touched only `report/` became empty. No commit or object under `report/` remains,
  and main's tree and v0.85.0's tree are byte for byte the trees before (63837cf, 3ae3b3d). The annotated
  tag points at the rewritten commit 9a48d19. The release v0.85.0 was re-created with the same notes and
  no assets, and its source archive lists the same 747 entries, none under `report/`. Only `main` and the
  tag were pushed, and there are no pull-request refs.
- Checked from outside, unauthenticated: the report at six old commits (from both lineages and the old
  tag) returns 404 under the organisation's URL and under the repository's former personal URL.
- **Commit ids and PR numbers this register and the log cite before this entry refer to the old
  history**, which is private now; each commit maps through the kept commit map. PR #85's merge,
  f578dc3 there, is 6debfe9 here. [2026-11-06: the second rewrite below changed these ids again; ids cited above that section no longer resolve in the public repository.]
- Five files still linked the repository's former personal URL: the four QCNN notes (not published)
  and the Space's README (not published). They link the organisation's URL now, as the 11 published
  model cards on Hugging Face already did, so no card needed republishing.

**After the rewrite (2026-11-03), by the owner's choices.** The demo host was put on the new repository's
`main` (035eb7e, bundle `index-DvhB42OF.js`), and its copies of the old history were replaced or removed
after their contents were checked against the private backup. On the deployed `main`, all 12 routes at desktop size show no layout shift, no contrast
failure, no table without a header cell, no unnamed element and no console error, before and after a
run, and the CKKS pages show the private-inference fixes. This machine's clone holds only the new
history: twelve scratch worktrees from Round 84, with uncommitted diffs, were saved to the private
backup and removed.

**The documents and MathJax (2026-11-03), by the owner's order.** The house form for mathematics (Round
55: inline in $`...`$, display in `$$...$$`) was enforced only against the wrong delimiters, so a formula
typed as plain prose passed. 88 sites in the tracked documents looked like formulas: 58 were formulas in
running text, now in the house form, most of them in this register (the $`2^{16}`$ masks, the CHSH relation,
the Chernoff and Hoeffding deviations); the other 30 are kept, being quotations in their source's own
typing, blockquoted output, display blocks or code that a line-based scan misread.
`tests/test_markdown_math_uses_the_house_style.py` now fails on a formula typed as prose (a power, a
one-letter subscript, a root or a logarithm written as a call, an inequality, a plus-minus or an
absolute value), reading paragraphs with code, math, display blocks and quotations removed; a seeded
sample holds the detector live, and a formula seeded into `docs/architecture.md` fails it.
- PI-13: the browser flood's bound is stated for the pages' own data, up to $`1.25 \times 10^{-14}`$ a
  slot (genomics), not "below $`10^{-14}`$" for all; the flood is not widened, because its coefficients
  have to stay under the modulus.
- PI-14: the imaginary-part check is a step of the node-seal upgrade (`docs/development.md`).
  **Since:** made with the upgrade to node-seal 7.1.0 in Round 86's batch 36, by `web/scripts/check_ckks_real_encoding.mjs`
  on node-seal's own build and without its decoder: the masks, weights and inputs encode to exactly antisymmetric
  coefficients, and the masked slots' imaginary parts stay below $`10^{-14}`$ (`docs/development.md`).
- PI-16: `docs/models-and-benchmarks.md` says what the models' records do and do not establish: files
  fixed by their Hugging Face revision, every recorded commit `-dirty`, no student with a commit, one
  data digest, and the ids before 2026-11-02 naming the old history. A test reads the records, so a
  retrain that changes one fails it until the text follows.
- Re-checked at the primary sources on 2026-11-03, against what the documents state: Microsoft SEAL
  4.7.2, OpenFHE 1.6.1, liboqs 0.16.0, node-seal 7.0.0 (npm's newest), TenSEAL 0.3.18, the MCP Python SDK
  2.3.0 (its advisories all fixed by 2.2.0, the floor), draft-ietf-ipsecme-ikev2-mlkem-09 not yet an
  RFC, and Polytune's `main` equal to the pin. `@huggingface/transformers` (4.3.1 locked, 4.3.2 out) and
  `@mlc-ai/web-llm` (0.2.84, 0.2.87 out) have newer patch releases and no advisory; they are not moved.

**Node 24 in the API image, and the filesystem server at 2.1.0 (2026-11-03), the round's carried item.**
The API image took Node from Debian trixie's `nodejs` package, which is Node 20, past its upstream end
of life on 2026-04-30 (Round 85 recorded it as not done). The official
`@modelcontextprotocol/server-filesystem` has declared `engines: node >= 24` since 2.0.0, which is
why Round 85 pinned 1.0.0.
- The image copies Node 24.22.2 LTS (2026-10-27) out of the official `node:24.22.2-trixie-slim` image,
  pinned by digest. The binary, npm with npx, and Node's licence are copied, nothing else, onto the
  same Debian release as the Python base. Debian's `nodejs` and `npm` are no longer installed.
- `qsh.mcp.fs_interop` pins 2.1.0, npm's newest. Its tools keep their names, and allowed directories
  are still given on the command line. `read_file` is deprecated in favour of `read_text_file`, which
  the interop test now asserts.
- Checked inside the built image: Node v24.22.2, npm and npx 11.19.1, no Debian `nodejs`, the pin at
  2.1.0 and liboqs 0.16.0. The real server, started by `npx`, listed 14 tools and returned the
  directory's file, and the result rode the quantum-safe envelope (authenticated, a tampered copy
  rejected, 7,206 bytes sealed). The repository's slow interop test passes in the image.
- `tests/test_r86_api_image_runs_node_24.py` holds the pinned Node stage on the Python base's Debian
  release, the absence of Debian's Node, and the server's engine floor against the image's Node. It
  fails on the previous Dockerfile.
- **Correction to Round 85, found by the fact-check sweep of 2026-11-03.** Round 85 recorded 1.0.0 as
  past the October advisories; that held for the SDK it resolves, not for the server itself. Four
  advisories of 2026-10-25 hit every server release from 1.0.0 below 2.0.1, among them a path
  traversal through a trailing quote or whitespace (GHSA-7rgq-gccq-qphx) and a case-variant path that
  creates files outside the allowed directories (GHSA-4gxg-m5jx-9j57). They are in the servers
  repository's advisory list and not in GitHub's global database, which a dependency audit reads, so
  the 1.0.0 pin was vulnerable for its two days. 2.1.0 is past them, and the test requires 2.0.1 at
  least.
- **The interop reported every tool error as a success.** The MCP Python SDK 2.x names the flag
  `is_error`; the code read 1.x's `isError`, which a 2.x result does not have. Inside the rebuilt
  image, reading a file outside the allowed directory now reports an error with the server's "Access
  denied - path outside allowed directories", and a file inside reports none. The result also names
  the protocol revision the handshake agreed, 2025-11-25, since a low-level `initialize()` performs
  the pre-2026 handshake.

**The fact-check sweep of 2026-11-03, by the owner's choice: four parallel read-only sweeps** (PQC,
protocols and regulation; QKD, QRNG and SDN; FHE, MPC and the models; agentic AI, MCP and the browser
runtime). They raised about 70 findings, each against a dated primary source, one of them high. Each is
re-checked at its source before it is acted on. The fixes land by area, in this order.

**The full deployment's filesystem-MCP endpoint, contained (the sweep's high finding).**
`/api/mcp/filesystem` passed the caller's `directory`, `tool` and `arguments` straight to the official
filesystem server, unauthenticated. The server has write tools, CORS allowed every origin, and the
compose file published the port on every interface. So any client on the network, or any page a user
of the full deployment opened, could read and write wherever the API process could. The threat model
said the server was "sandboxed to a use-case data dir". The public demo serves no `/api` and was never
exposed. All four of the owner's measures are applied:
- the folder is fixed server side, at the bundled public sample data (`MCP_FS_ROOT`), and a request
  naming one is refused;
- only read-only tools are accepted, at the endpoint and in the interop itself;
- CORS is off unless the operator names origins (`QSH_CORS_ORIGINS`), since the full stack's Caddy and
  the dev server both proxy `/api` from the page's own origin;
- the compose file binds the API to loopback.

Checked inside the rebuilt image, against the real server:
- a read lists the data folder;
- a write tool returns 400 and a request naming a folder returns 422;
- a path outside the folder comes back as the server's own "Access denied";
- a foreign origin gets no CORS header.

`tests/test_r86_api_filesystem_endpoint_is_contained.py` holds each of these, and all five of its tests
fail on the previous code.

### The channel's messages follow MCP 2026-07-28, and the panel's download carries a signed record

Both are the owner's choices on the fact-check sweep of 2026-11-03.

**The messages.** The channel called itself MCP while it signed `{"jsonrpc", "method", "params"}`, with no
id and no `_meta`, and replied with a request-shaped `tools/result`. REFERENCES.md said it "depends on
none of" revision 2026-07-28, which requires a string or integer id on every request, the protocol version
and client capabilities in `_meta` on every request, and `resultType` on every result, and requires a
custom transport to keep the JSON-RPC format and the per-request metadata model. It now sends a
`tools/call` request and, in Python, a JSON-RPC response. `serve_tool_call` refuses what the revision names:
-32600 for no usable id, -32602 for a missing `_meta` field or an unknown tool, -32022 with the supported
list for another revision, -32601 for another method; a tool that runs and raises is a result with
`isError`. Checked three ways:

- against the upstream JSON Schema for 2026-07-28, once, by hand: `CallToolRequest`,
  `CallToolResultResponse`, `JSONRPCErrorResponse` and `UnsupportedProtocolVersionError` all validate;
- against the MCP SDK's own types, in `tests/test_r86_mcp_messages_and_ai_provenance.py`;
- the browser's request text against Python's, byte for byte (`check_mcp_envelope.mjs` against
  `web/scripts/vectors/mcp_envelope_vectors.json`).

That comparison needed Python to stop writing spaces, since the browser's comment claimed "the exact same
bytes" while the two differed by a space after every separator. It also serves one method, so it is not a
complete MCP implementation, and `docs/architecture.md` says so and documents the three things the revision
asks of a custom transport. The browser sends no response, because no tool runs there.

**The record.** The gap analysis said only a future "download as PDF" button would change the Article 50(2)
answer, while the panel already offered a JSON download, and the file's own note said free-form text "cannot
carry metadata". The Code of Practice's Sub-measure 1.1.1 applies to content "exported in a data format that
supports attaching metadata", and its very-short-text exception is written into Sub-measure 1.1.2 only. So
the file owes signed, time-stamped metadata and no watermark, and it now carries it: `ai_provenance`,
ML-DSA-65 over a body holding the SHA-256 of `run.text`. Marking without detection "will not suffice" (point
70), so it ships with a check: a control on the panel, read in the tab and not uploaded, and
`scripts/verify_ai_provenance.py`. `tests/fixtures/ai_provenance_sample.json`, signed by the production
browser module, is read by both in CI, so neither side's format can move alone, and each edit is refused.

What it does not do is the gap analysis's table, and the file says so too. The key is made in the tab for one
file, so the signature shows the record and the text are unchanged since signing, not who signed them; anyone
can edit a copy and sign it again, or delete the record. The time is the visitor's clock. The glossary's
digital signature "enables secure verification of authenticity of the provider", and this one does not, which
the Sub-measure's exception for a "local deployment scenario" reaches for the key's handling and not for that
definition. These readings of the Code are this project's own.

**Also corrected, same sweep:**

- `mcp>=1.2`, in four documents, floored below releases with high-severity advisories. Requirements say
  `mcp>=2.2.0`, and now name all six advisories on 2.x; two are in the SDK repository's own list and not the
  global database, so pip-audit does not see them.
- C2PA 2.5 and c2pa-rs 0.91.0 replace "no released library implements" text bindings.
- server-filesystem is MIT and Apache-2.0, in transition, not "MIT".
- README's "signed tool results" was on the browser row, where no tool runs.
- The stand-in cohort used builtin `hash`, salted per process, under the word "deterministic"; it now uses
  SHA-256, and its docstring no longer says "privacy-preserving" of a number with no cohort behind it.
- Art. 6(1b) joins 6(1a) in the satellite reading, read at the Regulation's text.
- IGSR's consent wording replaces "open, unrestricted". The served payload keeps the panel's sample codes, by
  the owner's decision after reading those pages.
- The panel's agent key derivation uses @noble/hashes' HKDF, because Node's WebCrypto refuses an `info` over
  1,024 bytes, so the module could not run in the gate that checks it. The bytes are RFC 5869's (compared
  against the formula by hand at 2,382 bytes of `info`).

### Local-only names, the demo host's details, and a source no reader can open

All three are the owner's choices, on a pass that read every plan and order against the tree.

**Local-only names.** The tree named local files: `scripts/ci_local.sh` held one filename as `\u` escapes,
which decode, and `Makefile`, `.gitignore`, `.dockerignore`, `ci.yml`, `check_secrets.sh` and a test named others
and said where they live. This register carried a stamp per round about one of them. Now nothing names
them. `.gitignore` and `.dockerignore` keep every root Markdown file local unless it is on a short list, which is
stronger than the names it replaces, since it also covers a file nobody thought to list. `check_secrets.sh` fails on
any other root Markdown file tracked, and reads any names it should look for from the git-ignored `.env.demo`.
Gate 17 of `ci_local.sh` runs whatever local gates this machine declares there; a clone has none. The old text
stays readable in the history until the rewrite this round ends with.

**The demo host.** The docs said another project's proxy held the demo's ports, listed how the host was hardened,
and gave its size in six files; the compose override and a test carried the other project's network name. They now
give a generic recipe for running behind a reverse proxy. `PROXY_NETWORK` has no default, so a run without it fails
loudly, and the value lives in `.env.demo`. "It fits a 6-core / 12 GB / 100 GB box" had no measurement behind it, so
it goes too.

**The source.** About 30 tracked lines cited a confidential document as "the report", some publishing a target or a
quoted sentence. They now state the requirement as this project's own. The numbers tests hold, such as an attack F1
of 0.93, stay as this project's thresholds.
`tests/test_r86_nothing_cites_a_source_readers_cannot_see.py` keeps those phrases out.

**One hole closed.** `check_secrets.sh` still exempted the technical report's four PDFs from "no PDF the tree has
dropped", with a comment saying the history would be kept. It was rewritten on 2026-11-02, so the exemption protected
nothing and would have let an old branch carrying them pass. It is gone.

**One host allowed.** The business page sits under the demo's registered domain, on GitHub Pages, so it does not name
the box. By the owner's choice `QSH_PUBLIC_HOSTS` in `.env.demo` lists it, and an occurrence of a listed host is removed
before the domain is looked for; nothing else is excused, and a test holds that. No tracked file links it yet.


### Corrections from the fact-check sweep, read at the sources (2026-11-03 to 2026-11-05)

Four sweeps and nine readers of the tree, each finding checked at its primary source before it changed anything, in a
browser where a script is refused. Held by `tests/test_r86_facts_from_the_sweep.py` where a test can hold it.

**A position that moved.** BSI's TR-02102 page, updated 2026-10-02 after RFC 10024, says SecP256r1MLKEM768 and
SecP384r1MLKEM1024 will be recommended in the next TR-02102-2 and can already be used TR-compliant in TLS 1.3, and that
X25519MLKEM768 can also be used. The Overview page and the roadmap still gave the January position, which the PDF they
cited keeps. NSA's QKD page, which scripts cannot read, was read in a browser and is quoted. cnss.gov could not be reached,
so CNSSP 15's dates are now marked as read through the FAQ. Japan's 2035 is a target for government agencies' systems, from
the National Cybersecurity Office's interim report, and its page listed no roadmap on 2026-11-03. EO 14413 has its number,
IR 8547's replaced PDF has its hash, and the Federal Register held no FAR rule on 2026-11-05.

**The clock's scope column.** Art. 50 binds more than chatbots and synthetic media, FIPS 140-2's historical date binds
federal agencies in two countries rather than "procurement", NIST's dates are an announced schedule since SP 800-131A
Rev. 3 is still a draft, and OMB M-26-15 reaches further than EO 14412's two categories.

**What a published module or standard could prove wrong.**

| Where | Was | Now |
|---|---|---|
| `qkd/sdn_controller.py` | status `OPERATING`, two roles | `etsi-qkdn-types`: `ENABLED`, `ACTIVE`, and `TRANSCEIVER` |
| `qrng/health.py`, `clientQRNG.ts` | the bound divided by $`L`$, its $`Z`$ called one-sided, section 4.4.2 misquoted | SP 800-90B section 6.3.1: $`L-1`$, and 2.576 is the two-sided 99% value; the quote matches |
| `qkd/decoy_reference.py` | arXiv v2's numbering | v5's, the one with the one-decoy section; transmittance is Eq. (5) |
| `qkd/qsdc.py` | a wrong author list | Mannalath, Zapatero and Curty, PRL 135, 020803 (2025) |
| `qkd/kme.py` | "clause 5" | GS QKD 014 clause 6.1, Table 9; 352 is the example value |
| `references/net-key-schedules.md` | no errata | RFC errata 8775, 9022, 9036 and the IANA values |
| `metrics.py` | Web XSS F1 "0.11" | 0.18 to 0.79; 0.11 is its recall (Engelen et al., Table II, read in the PDF) |

**Papers read past the abstract.** Safhire v2 says up to 7.6x against Orion and 7.4x against Concrete-ML, where v1 said 1.5x
to 10.5x. ePrint 2026/1627 was retitled. Sidhu et al. has a v2 with new authors, so the entry pins v1 and says what moved.
Bilgi et al. v2 is an edge-centric GNN on HEonGPU, 5.31 s per queried transaction on one RTX 5090 with the graph held
in plaintext. Trimming's v2 carries its author's doubt about its own idea, so the registry stops calling it a direction
that would qualify anything. New entries for ePrint 2026/2490, 2575, 2546, 1671, 2524 and 2675, none of which changes a
number here: 2026/2546 belongs to `references/he-scheme-selection.md`, because an exact scheme is no way out of the
decryption-results problem.

**Claims about what runs here.**

- A malicious MPC participant has no mitigation: the threat model named identifiable abort and QOT test rounds, and neither
  exists. The QOT sketch is in no flow, so the Overview page, the architecture document and the findings stop putting it in
  one, and the use-case page stops crediting Zhang et al. for what it runs.
- "The diagram illustrates the WAN two-party deployment" described a deployment that has never existed.
- "GPU MPC" for non-linear layers: hpmpc's GPU code covers matrix multiplication and convolution, so the submodule table
  says so.
- "2026-standard", "the 2026 QML-IDS standard" and "de-facto standard" were this repository's own labels. EncFormer is a
  preprint, and the linear-to-FHE split is a line of work, named as one. Clifford against T is an analogy, not a fact about
  the gates, every one of which is linear. `ReLU([x]) = [x] * [x>0]` had lost its operator.
- The optimiser is a regression surrogate with coordinate ascent in the full deployment, and coordinate ascent on the page,
  so it stops being "an AI optimizer" in the text.
- The signed explanation is under a per-run key. It shows the record is unchanged since signing and not who signed it, and
  anyone can edit a copy and sign again, so "tamper-evident, regulator-facing" goes, and the panel says so.
- `explainability.py` said supervisors "already expect" SHAP and that the background mean is securely aggregated. Neither SR
  11-7 nor GDPR Art. 22 names SHAP, the mean is the dataset's, and there are no counterfactuals. "(c) MET" in the findings now
  says what holds: input privacy by the QOTP theorem, correctness tested at four depths, nothing checking a deviating server.
- "The teachers already sit at or above their published baselines" holds for one of five, so the model-strategy note gives
  all five. Two references and a log note still called 0.883721 the shipped medical accuracy, two rounds after the
  retrain at $`c = 0.5`$ moved it to 0.953488, level with logistic regression at seed 0 and behind it over five seeds.
- The Value page's headings said Q-Day "is being pulled forward" and resource estimates are "collapsing" over cards that say
  estimates are falling. They say that now.
- The Space's README described a capability probe and a REMOTE label that do not exist; the Rhombus repository's name
  went from the scripts since nothing depends on it; `Makefile`'s OpenFHE segfault no longer reproduces.

**Licence text.** `submodules/HEonGPU` moved to enCRYPTON-labs and is 156 commits past the pin, and hpmpc one. tfhe-rs is BSD
3-Clause Clear with the patent grant withheld, not "research only". The maintenance rule is one number in one place, 12
months, by the owner's choice, and an advisory with no fix fails a dependency at any age.

**The box, read again.** AlmaLinux 9.8, kernel 5.14.0-687.65.1, driver 620.70.06, nvcc 13.5.37. A GPU figure dated before then
ran on 9.7, nvcc 13.0.88 and driver 580.105.08, and `docs/development.md` says so.

### The panel's runtime files come from this site, and a run releases what it loaded

**What the wire showed.** The real agent run of 2026-11-05 fetched ONNX Runtime's wasm from `cdn.jsdelivr.net`, which `CS12`
said could not happen: Transformers.js points ONNX Runtime there when it loads, unless `wasmPaths` is already set
(`backends/onnx.js`). `clientAI.ts` keeps the library's choice of build and changes the host. The wasm files were already in
the bundle for the inference stage, so this adds two `.mjs` files, 78 KB.

**WebLLM's libraries.** Its default fetches them from `raw.githubusercontent.com/mlc-ai/binary-mlc-llm-libs`, a repository with
no licence file, while MLC-LLM and TVM are Apache-2.0. By the owner's choice `scripts/build_webllm_libs.sh` builds them from
source, at the commits upstream's own commit message names (MLC-LLM `44fd06d`, TVM `e345029` by way of `mlc-ai/relax@629cc658`),
and `web/public/webllm/0.2.87/` serves them with a manifest, `/licenses/webllm-libs.txt` with the notices. Two things the
documentation does not say: its Emscripten 3.1.56 cannot read what an LLVM 21 TVM writes, so the script uses 4.0.23, the
version TVM's own CI installs; and the Linux wheel `mlc-ai-nightly-cpu` is 0.26 against the source's 0.28, so TVM is built too.
Each library is 2-3% larger than upstream's, with the same imports bar `proc_exit`.

**A leak caught before it shipped.** The first build carried the build directory in 221 strings, the local user name with it:
clang writes source paths into assertion messages and function names. Upstream's libraries carry their builder's home the same
way. The script maps the directory away, and refuses to finish if it appears in a library.

**The weights are pinned now.** WebLLM read `resolve/main`, under a page that says a visitor must not silently get a different
model. Its record now comes whole from the config, with each repository's revision and the library's SRI hash. Transformers.js
did honour its pin; it also asks `resolve/main` for five files' sizes first (`pipelines.js`, `get_file_metadata(model, file)`
with no options), for its progress total, and takes the bytes from the pinned revision. That is upstream's call, noted here.

**The model list.** Llama-3.2-1B goes, by the owner's choice: its licence asks for "Built with Llama", a copy of the agreement,
a notice and its use policy, and the panel carried none of them. No model on the panel had a licence row; `DATA_LICENSES.md`
section 5b has them all. The f32 SmolLM2 was labelled 376 MB and is 206 MB, the same download as f16, and Qwen2.5 had no
size at all. Labels are now computed from bytes summed at the pinned revision.

**Cancel and resume.** plan18 asked for a cancel on large downloads, and there was none. It now reaches a download through
Transformers.js's fetch hook or WebLLM's `unload`, and an answer through a stopping criterion or `interruptGenerate`. A
lost request no longer ends a WebLLM load: 3 of 6 downloads on this machine stopped at the first failed shard with the rest
cached, and the one whose cause was captured was Chrome's `ERR_NETWORK_CHANGED`. Up to `web.webllm_load_attempts` loads now run,
fetching only what is missing.

**Two leaks in the run itself.** Each Transformers.js run opened an ONNX session and released none. Each WebLLM run built an
engine and unloaded none, so a second run held two models on the GPU. Sessions are disposed; WebLLM keeps one engine and
reuses it for the same model.

**Smaller corrections, read at the source.** A message said ONNX Runtime Web implements only `ai.onnx`: its WebGPU and JSPI wasm
builds leave `ai.onnx.ml` out and its plain build runs it. `MLDeviceType` left the WebNN draft of 2026-10-21, so the probe asks by
`powerPreference`. WebGPU's `isFallbackAdapter` now comes before the name check. Two records and this register had WebNN in an
origin trial, which was disabled on 2026-03-27 before it ran. WebGPU's Linux default is dated. `shader-f16` is absent on some
Qualcomm adapters, not "essentially all". WebKit's seven days are of Safari use without interaction, and it does not say
`persist()` avoids them. "Bank A and Bank B meet over a WAN" described no run. One CI job failed because Chrome took more
than ten seconds to start, so the scans wait a minute.

### The satellite page checks its published student under CKKS

The owner chose to build this. The page ran no homomorphic evaluation, and the registry's `satellite_comms.opssat_student` was
labelled CKKS-evaluable with no code path that did so in a browser. It now evaluates that student on all 529 segments of
the benchmark's test partition, the same check telecom runs, and draws the same agreement figure on the plane
`real_2d.json` already uses.

**What had to be exported.** A pipeline student publishes `mean` and `scale` as null, because its ONNX graph applies them, while
a CKKS client must apply them before encrypting. They come from the graph's `Scaler` node. With them, the expansion and the weights
outside the graph reproduce the graph's label on all 529 rows, and its probabilities to $`6.5 \times 10^{-7}`$. Plaintext figures from those
rows: accuracy 0.958412, minority-class F1 0.904348, AUC-PR 0.968084, which is the model card's F1 and its teacher-tracking
AUC-PR, on the rows the card names.

**What it establishes.** Agreement between encrypted and plaintext scores, and nothing about this run's telemetry. The page's
verdict is still the separate demo regression, in plaintext. The expansion and the z-scoring are computed on the client's
plaintext before encryption, and each score is decrypted and its sign read in the clear, as on telecom. The check runs in the
TypeScript of `realData.ts` and in scikit-learn in the builder, and one wrong term in the expansion would flip rows, so
`tests/test_r84_c3_encrypted_heldout_in_node.py` holds the browser's flagged count to the builder's.

**Measured in a real browser.** 529 rows in 34 ciphertexts of up to 16 rows, 1245 ms of encrypted work (36.6 ms per ciphertext, 3.07 ms per rotation), 0
mismatches, worst deviation $`2.72 \times 10^{-8}`$ and median $`5.75 \times 10^{-9}`$, smallest plaintext margin $`3.00 \times 10^{-2}`$, so no decided row could have flipped. Accuracy against the labels is
0.958412 against a majority baseline of 0.7864. Machine and browser as in `docs/development.md`.

**One more defect from sampling.** distilGPT-2 is a completion model, and on the panel's prompt 2 of about 10 runs came back as nothing but newlines, with others
repeating "PSI-based". `no_repeat_ngram_size` 3 gave text on 24 of 24 sampled runs and no such repeat. The reply is still nonsense, which the panel says it may be.


### What CI and the image install is what a lock names

By the owner's choice the floors stay in `requirements-*.txt`, and `requirements.lock` records what they resolved to, 121 packages with hashes,
for the CPU tier the image and CI both use. Until now each installed whatever the floors resolved to that day, so two builds of one
commit could differ, and CI could pass on versions the image never saw. `tests/test_requirements_lock_is_current.py` fails if an input changes
and the lock was not regenerated (the digest is seeded with a moved floor), and if a floor is not met by what is locked.

**The filesystem MCP server had the same gap.** `npx -y ...@2.1.0` pinned one package and resolved the rest afresh on each install. The API image now
installs it from `docker/mcp-fs/package-lock.json`, and the result says which way it was started. Locking it is what showed the next thing: `npm audit` reports
two moderate advisories against 2.1.0's dependencies (GHSA-3g3m-2fjr-6pw4 in `glob`, GHSA-g3hv-75wg-m249 in `minimatch`), and 2.2.0, published on 2026-11-04,
clears them. It is pinned now.

**The audit reads the locks.** `scripts/audit_deps.sh python` runs pip-audit on what the image installs, and nothing audited the Python tier before. It found nothing on
2026-11-06. PyPI's lookup skips `torch` and `torchvision` because of their `+cpu` local version, with only a note, so they are asked about again under their public versions.

**Base images too.** `caddy:2-alpine`, `node:22-alpine`, `python:3.12-slim-trixie` and three `:latest` monitoring images were whatever the registry held that day, including the image the
demo serves from, so each is pinned by version and digest. The web image uses `npm ci` rather than `npm install`, which may rewrite the lock it was given.

**The full deployment, walked.** The plans asked for it in a browser in both modes, and only its image had been probed. Built from these locks and brought up with compose: all five use cases
ran by `POST /api/run/<id>` and a WebSocket in 4 to 12 s, Start, Start stepwise, Step, Resume, Pause, Restart and Stop each changed the state as labelled, the route audit passed with no console error and layout shift
at most 0.031, and the filesystem endpoint answered from the locked server. The standalone Let's Encrypt path of `docs/deployment.md` is not walked: it needs a public domain and ports of its own.
A cost of walking it here: the API container writes run records into the bind-mounted `results/` as root, and the next local test run that reuses a run id fails
with a `PermissionError`. `docker run --rm -v "$PWD/results:/r" --entrypoint chown qsh-api -R "$(id -u):$(id -g)" /r` hands them back; `docs/deployment.md` says so.

### The OPS-SAT student's Hub card and weights say what the page now runs

By the owner's choice, after the satellite page began checking `satellite_comms.opssat_student` under CKKS. Its card still said no code path did, and its
`weights.json` published `mean` and `scale` as null because the ONNX graph applies them, so an encrypted client had to read them out of the graph. The
card is regenerated from the registry, and `weights.json` gains a `ckks_client` block: the expansion and the scaler a CKKS client applies before
encrypting, read from the graph's `Scaler` node by `scripts/data/build_heldout_payloads.py`. `input` is unchanged, so the ONNX path reads exactly what
it did. `distil.save_student` writes the same block for any pipeline student it trains from now on.

Not retrained: the rules forbid retraining a shipped model for a better seed, the student already tracks its teacher (AUC-PR 0.968055 against 0.968107),
and the same run would reproduce it. Published as revision `b1c32f6`, re-pinned; the ONNX graph is byte-identical to the previous revision's
(SHA-256 `008ce438...`), and the card and weights on the Hub match the files here.

### The Python tiers' circuits run on one configured simulator, and the GPU ones were measured

By the owner's choice of the whole GPU path. Four modules wrote `qml.device("default.qubit", ...)`, so the GPU simulators the full deployment can install had no way in.
`quantum_sim.device` now chooses, through `qsh.quantum_device`, and stays `default.qubit`: at the 4 to 9 wires the shipped circuits use, every backend answers in a few
milliseconds (`docs/models-and-benchmarks.md`). A simulator PennyLane cannot load is an error naming the setting, not a quiet return to the default.
`tests/test_r86_quantum_device.py` holds the QCNN and the hybrid network to the same outputs on `lightning.qubit` and, where it is installed, `lightning.gpu`, which
it is on this machine now.

**What the measurement corrected.** Qiskit Aer GPU was recorded as unable to target Blackwell `sm_120` and unreleased since 2024. Version 0.18.2, released
2026-10-26, ran a 28-qubit state vector on this GPU in 825 ms, so four files stop saying so. CUDA-Q 0.16.0.post1 and `cuquantum-python-cu13` 26.9.0 want different
`custatevec-cu13` releases, so they cannot share an environment, which `requirements-gpu.txt` now says.

**And one silent fallback.** A `config.yaml` that did not parse was replaced by the defaults without a word, so a run reported the defaults' results under a file that
said something else. It is an error now.

### The GPU runs the hybrid's linear half, and measuring it found four defects

By the owner's choice of the whole GPU path. `HeongpuBackend` raised, because HEonGPU has no Python API, and the benchmark's "GPU" row was
one multiply timed in HEonGPU's own example benchmark: none of this project's arithmetic. A pybind11 module over HEonGPU v2.1.1
(`native/heongpu_py`, built by `scripts/build_heongpu.sh`) now runs the seven operations the backend protocol needs, and the backend is
offered as `heongpu-gpu` only where it loads. Measured 2026-11-06: the linear half is 19.5 times faster than TenSEAL at both sizes, the
medium inference 5.7 times (297 to 52 ms), and the MPC half, still MPyC on the CPU, is now three quarters of a GPU row
(`docs/models-and-benchmarks.md`). The example-benchmark row, its run script and the adapter function that read it are removed, and the
submodule moved from `1928a14`, 156 commits behind, to v2.1.1.

**What measuring found.**
- *The module carried no code for this GPU.* The binding's `project()` set nvcc's default architecture, 75 under CUDA 13, before
  HEonGPU's CMake ran, so HEonGPU took it as given and skipped its own detection, and the driver recompiled Turing PTX for `sm_120` at
  load. The checklist's row G1 asks for exactly this check, and it had not been run on this project's own module. The build now passes
  the GPU's architecture and fails when `cuobjdump` finds no code for it; the check was run against the first module and failed. The
  times did not move, 0.2195 ms for the 33-value dot product either way.
- *The binding passed vectors as Python lists,* and building a list of 4,096 complex numbers cost more than the GPU's mask. NumPy
  arrays took the mask from 0.383 to 0.115 ms and the medium linear half from 24.9 to 13.2 ms.
- *A run that selected `heongpu-gpu` encrypted its inference on the GPU and timed its benchmark row on TenSEAL.* `_hybrid_bench_row`
  mapped every other name to TenSEAL, a fallback written while HEonGPU had no binding. It takes HEonGPU now and raises on a name it
  has no backend for. `tests/test_r86_heongpu_backend.py` runs the dense and the CNN pipeline with HEonGPU selected, and fails with
  the old mapping put back.
- *OpenFHE's time was put down to the wrong cause.* Its 33-value dot product read 594 ms, first taken for the effect of other load; an
  idle machine read 577. The thread count moved it: 81 to 577 ms at OpenMP's default of 20, 41 to 54 at 6. The benchmark script now
  records the count, and the table is at 6.

**Also.** The availability probe built a GPU context and its keys for every registry, and every pipeline builds one; it runs once per
process now. Every file that called HEonGPU a "build-gated reference adapter", the Overview page among them, says what runs.
`DATA_LICENSES.md` names what the module links (NTL statically, LGPL-2.1-or-later; GMP dynamically) and that nothing distributes it,
and corrects two of its own statements: that both submodule pins were their upstream heads (hpmpc's is one commit behind, a deleted log
file), and that `.dockerignore` excluded the module's build tree, which it did not until now. Its rule against recursive submodule
initialisation keeps its reason and gains the exception HEonGPU's build needs, inside its own directory only. The hybrid table's CPU
rows, measured on 2026-10-27 before every slot was masked, were measured again with the GPU rows on one day.

### What the round's readers found a run could get wrong, fixed where it lived

Nine readers went through the plans, orders and records against the code (2026-11-05), and these functional findings were
still live on main. The owner chose the fix for each that had more than one (2026-11-06). `tests/test_r86_reader_findings.py`
and `web/scripts/check_student_cost_rows.mjs` hold them, and each was seen to fail with its defect put back.

- **Telecom's encrypted-cost row was sized by an invented MLP.** Its student records `n_parameters` where the distiller
  writes `student_params`, and both readers asked for the second only, so the quantum row's latency was multiplied by 9
  and the use-case card printed no size. One helper reads either key.
- **The MPC selector changed nothing.** It offered MP-SPDZ and hpmpc, which no stage ran; the family names only MPyC now,
  the page shows it as text, and the browser's offline mirror of the options is held to the registry.
- **The eavesdropper flag read the retired score's threshold**, in both tiers, and the MCP telemetry tool a literal, while
  the QKD stage aborts at `qkd.pp_threshold`; so did the posture facts' "aborts above" and the QKD chart's line. All read
  that now, and on the Validations page only the newest of overlapping QKD runs writes the table.
- **The retired 0-100 security score was still computed, signed and exported.** By the owner's choice it is removed from
  both tiers, as the advantage score was in Round 84: `security.py`, its config section, the result field, the browser's
  scorer and the arguments that only fed it.
- **The full deployment's medical page never reached its CNN, and the CNN read another corpus.** Its path defaulted to
  PneumoniaMNIST and the image baked that, while the config, the published student and the browser are BreastMNIST. By
  the owner's choice the page sends `dataset=medmnist`, the path reads `benchmark.medical_cnn`, the image bakes
  BreastMNIST and fails to build without it, and the run names its class from MedMNIST's label map, because the two
  corpora's 0 and 1 mean opposite things. A missing dataset raises: synthetic images stand in only where a test sets
  `QSH_ALLOW_SYNTHETIC_IMAGES=1`.
- **Five Hub cards named a companion their table did not contain, and one model's headline was not in its record.** The
  card states only keys its record carries; Telemanom's companion is the recorded `published_full_channel_f0_5`, a
  figure from the paper and labelled so; the published `telecom_ids.qml`, a random forest, takes the forest's macro F1 as
  its headline. The six cards were republished, README only, after every other file was checked byte for byte against
  the pinned revision (owner's choice); the revisions are re-pinned in `models/metrics.json`.
- **Literals the config already had**: the qubit range (2 and 14, at three sites), the quantum row's sample count (6 and
  8) and the large tier's calibration count (4).
- **Unused code**: `clientBenchmark`, `clientAliceBob` and the helpers only they used, the browser's `MODEL_SIZES`, and
  the `api.ts` wrappers no page called. The endpoints stay for direct API clients.

**Dated re-checks the register had no executor for**, written so the deadline gate fires on them:

- **BLOCKED UNTIL 2026-12-03.** The AI Act's Article 111(4) transition for systems placed on the market before 2 August
  2026 ends on 2 December 2026 (`docs/ai-act-art50-gap-analysis.md`, `docs/pqc-roadmap.md`). Re-read the Commission's
  Article 50 guidance and the Code of Practice for anything issued at the transition's end, and correct both documents.
  **DEADLINE EXECUTED Round 86** (read at source on 2026-12-03, 09:30 to 09:50 JST). EUR-Lex's Regulation (EU) 2026/1744 adds
  Art. 111(4) as recorded: providers of generative systems placed on the market before 2 August 2026 "shall take the
  necessary steps in order to comply with Article 50(2) by 2 December 2026". Nothing was issued at the transition's end:
  the Commission's Code of Practice page was last updated on 25 November 2026 and its Article 50 FAQ on 24 July 2026,
  and no Commission news item dated 2 or 3 December names Article 50. Both documents, the regulatory clock and the
  Agentic AI panel's comment now state the transition in the past tense; the comment also said the final guidelines
  landed on 20 July 2026, the draft's approval date, and now gives the adoption, 5 November 2026 (C(2026) 7702 final).
- **BLOCKED UNTIL 2026-12-03.** ETSI's TB approval of GS QKD 015 ed3 and GS QKD 014 ed2 was scheduled for 2026-12-02 (this register,
  above). Read their status at ETSI, update the QKD-SDN control plane's references and name the versions where the pages cite them.
  **DEADLINE EXECUTED Round 86** (read at ETSI on 2026-12-01). Neither approval is scheduled for 2026-12-02 any more: ETSI's work
  programme gives RGS/QKD-014ed2_KeyDeliv as a stable draft (V1.3.1, 2025-06-02) and RGS/QKD-015ed3_ContIntSDN as a stable draft
  (V2.1.2, 2026-05-27), both with TB approval targeted for 2027-06-30 and publication on 2027-08-11 as V2.1.1 and V2.2.1. The
  published editions are unchanged: GS QKD 014 V1.1.1 (2019-02), GS QKD 015 V2.1.1 (2022-04); also GS QKD 004 V2.1.1 (2020-08),
  018 V1.1.1 (2022-04) and 020 V1.1.1 (2026-06). The control plane's references (`references/REFERENCES.md`, `docs/pqc-roadmap.md`,
  `src/qsh/qkd/kme.py`) say so, and the control-plane card and the network card name the editions where they cite them.
- **BLOCKED UNTIL 2027-07-01.** ETSI targets TB approval of GS QKD 015 ed3 and GS QKD 014 ed2 for 2027-06-30 (above). Read their
  status at ETSI; if published, decide whether the control plane and the key delivery move to the new editions.
- **BLOCKED UNTIL 2026-12-20.** EO 14413 section 3(a) directs a National Quantum Strategy update within 180 days, about 2026-12-19 (this register,
  above). If it or section 5 carries a migration or deployment directive, cite it in `docs/pqc-roadmap.md` as a roadmap instrument.
  **DEADLINE EXECUTED Round 86** (read on 2026-12-19 at 10:5x JST, the evening of 2026-12-18 in Washington). No updated
  Strategy: quantum.gov's strategy page still leads with the 2018 overview and its newest news item is of 2026-09-17,
  and the Federal Register has no document naming the National Quantum Strategy since 2026-11-01. The 180 days end on
  2026-12-19, a Saturday, so the roadmap cites none yet; the next line re-reads it.
- **BLOCKED UNTIL 2026-12-23.** Read quantum.gov, the White House's OSTP pages and the Federal Register for EO 14413's
  updated National Quantum Strategy (due about 2026-12-19). If it appeared and it or section 5 carries a migration or
  deployment directive, cite it in `docs/pqc-roadmap.md`; if not, say so and set the next date.
  **DEADLINE EXECUTED Round 86** (read on 2026-12-23 at 00:1x JST, the morning of 2026-12-22 in Washington). No updated
  Strategy: quantum.gov's strategy page still leads with the 2018 overview, its strategy-documents page lists only
  older documents, its news page's newest item is of 2026-09-17 (its sitemap dated 2026-09-18 for posts and 2026-09-24
  for pages), the White House OSTP news page's newest item is of 2026-12-14, and the Federal Register API has no
  document naming a National Quantum Strategy since 2026-11-01 (its term search returns three documents, none a
  strategy update). The 180 days ended on 2026-12-19 without it, so no migration or deployment directive is cited in
  `docs/pqc-roadmap.md`.
- **BLOCKED UNTIL 2027-01-15.** Read quantum.gov, the White House's OSTP pages and the Federal Register again for EO
  14413's updated National Quantum Strategy; cite it in `docs/pqc-roadmap.md` if it carries a migration or deployment
  directive.
- **BLOCKED UNTIL 2026-12-19.** The FHE.org 2027 poster's notification is due 2026-12-18, and until then `main` keeps what the poster states and cites
  (`tests/test_poster_freeze_until_the_notice.py`). After it: lift that gate. The node-seal upgrade came first: on 2026-12-06 the
  owner chose to move to 7.1.0 before the notice, and Round 86's batch 36 made it, with the poster's CKKS parameters and
  `clientFHE.ts` unchanged and the gate checking the move.
  **DEADLINE EXECUTED Round 86** (2026-12-19). The notification came on 2026-12-18, and batch 46 lifted the gate: the
  checks on the eleven cited files, the CKKS parameters and `clientFHE.ts`'s bytes are gone, so `clientFHE.ts` may change
  again; what stays checks the node-seal move and the development guide's line for a reader who follows the poster's link.
- **BLOCKED UNTIL 2026-12-20.** The FAR Council's proposed rule was due within 180 days, about 2026-12-19
  (`docs/pqc-roadmap.md`, this register above). Read the Federal Register and update the roadmap's row.
  **DEADLINE EXECUTED Round 86** (read on 2026-12-19 at 10:5x JST). The Federal Register's API lists no document of the
  Federal Acquisition Regulation System since 2026-12-01, and its public-inspection list, which already holds the issues
  of 2026-12-21 and 2026-12-22, has none naming the FAR, quantum or cryptography. The roadmap's row says so, dated; the
  180 days end on a Saturday, so the next line reads the following issues.
- **BLOCKED UNTIL 2026-12-23.** Read the Federal Register (the issues of 2026-12-21 to 2026-12-23 and the public-inspection
  list) for EO 14412 section 6(c)'s proposed FAR rule. If it appeared, cite it in `docs/pqc-roadmap.md` and the regulatory
  clock's row; if not, record that the 180 days passed without it.
  **DEADLINE EXECUTED Round 86** (read on 2026-12-23 at 00:1x JST, the morning of 2026-12-22 in Washington). The
  Federal Register API lists no document from the Federal Acquisition Regulation System published since 2026-12-01
  (the issues of 2026-12-21 and 2026-12-22 carry 117 and 114 documents); its public-inspection list holds 142 documents
  for the issue of 2026-12-23, none from that system, none about quantum or cryptography and no proposed FAR rule
  (four Defense Federal Acquisition Regulation Supplement information-collection notices); term searches
  of the 12/21-12/23 issues for "post-quantum cryptography" and "cryptographic" return none. The 180 days ended on
  2026-12-19 without the proposed rule; `docs/pqc-roadmap.md` and the clock's `us-federal-far-proposal-due` row say so,
  dated 2026-12-23.
- **BLOCKED UNTIL 2027-01-15.** Read the Federal Register again (its issues and public-inspection list) for EO 14412
  section 6(c)'s proposed FAR rule; if it appears, cite it in `docs/pqc-roadmap.md` and the regulatory clock's row.

### The finance page draws its decision curve, and three records catch up with decisions

**The decision curve (the owner's choice, Round 29: "add the decision curve and cite the source").** The citation
landed in Round 31 and the curve stayed in the technical report, which left the repository on 2026-11-02, so the page
showed none. The finance verification card now draws net benefit across threshold probabilities for the published
`finance_aml.gbm`, from the 8,192 rows of its evaluation sample scored in the tab, against treat-all and treat-none
(Vickers and Elkin 2006):

$$NB(t) = \mu\,\mathrm{TPR}(t) - (1 - \mu)\,\mathrm{FPR}(t)\,\frac{t}{1 - t}$$

- **The rate $`\mu`$ is the window's, not the sample's.** The sample draws each class of the test window on its own and
  holds 164 laundering rows (2.0%); the window holds 2,321 of 1,523,504 (0.152%). Drawn that way the two rates are
  unbiased and the prevalence is not, which is the case-control estimator of Pfeiffer and Gail (Biometrical Journal
  62(3):764-776, 2020, eq. 11). Measured against the whole window, at $`t = 0.01`$: the window's own net benefit is
  5.44 per 10,000 transactions, the page's estimate 6.26 with a pointwise 95% interval of 5.07 to 7.45, and weighting
  by the sample's 2.0% would read 95.4. The window lies inside the sample's interval at 40 of the 43 thresholds drawn,
  at most 2.08 standard errors away (`docs/measurements/finance-decision-curve-2026-11-06.json`,
  `scripts/measure_decision_curve.py`, which runs the graph the page downloads, pinned by its SHA-256).
- **The score is calibrated first**, because $`t`$ is a risk: the record's Platt map (fitted on the validation window,
  710,969 rows and 801 events). Over the window the calibrated curve is ahead of the graph's raw output below
  $`t \approx 0.018`$ (9.81 against 7.91 per 10,000 at 0.002) and behind it above (1.98 against 2.29 at 0.05): a
  two-parameter map is not exact in the upper tail, and isotonic regression scores better on CORP's miscalibration
  term (`scripts/train/finance_aml.py`).
- **The trainer's operating point, 0.3869 on the raw score, is a calibrated risk of 0.129**, about a 1-in-8 suspicion
  and above the range the use case declares, 1-in-500 to 1-in-20. The page says so under the chart.
- **One owner for the range.** `decision_curve.curves.finance_aml` in `src/qsh/config/defaults.py` holds the five
  thresholds; the BFV scorecard's trainer read the same five as its own literal and reads the config now, and the
  published `scorecard.json` records them.
- **Not subject to the 200-event floor.** That floor is for a flexible calibration curve; this curve estimates two
  rates with an interval, from a map fitted on far more events.
- **The CKKS student's private-inference output gets no curve.** It is distilled to the teacher's uncalibrated
  probability and has no calibration map of its own, so its outputs are not risks a threshold can be read against.
  *Reopens if* a map is fitted for the student on the validation window.

`tests/test_r86_decision_curve.py` holds the estimator (it equals plain net benefit at the sample's own rate, corrects a
synthetic enrichment the uncorrected form misses by more than ten standard errors, and covers at close to 95% over 300
draws), the browser's copy against Python through esbuild, the page reading the window's rate from the record, and the
single owner of the range. Each was seen to fail with its defect put back: the sample's rate in either language, a
dropped $`1 - \mu`$, the scorecard's literal restored and a standard error without its false-positive term.

**Three records that had been decided and not written down:**

- **Lee et al., arXiv:2106.07229, as a relation on the agreement figure** (the owner's choice, Round 36). A ResNet-20
  under RNS-CKKS with bootstrapping and approximated ReLU reports "98.67% identical results" to its plaintext model on
  CIFAR-10. Every agreement figure here encrypts one linear layer at one multiplicative level, so it should agree more
  often, and the caption says neither figure ranks the other. `references/REFERENCES.md` has the entry.
- **CERBSim `webgpu` declined on its licence** (the owner's choice, Round 40): LGPL-2.1-or-later, recorded in
  `DATA_LICENSES.md` section 7 beside QKDNetSim with a reopening condition.
- **marimo's fifth condition is met**, and the 2026-11-01 re-check above said otherwise by reading its open issue #575
  as a missing feature. marimo 0.25.0 (2026-09-23) ships `marimo export html-wasm --offline`, "self-contained
  WebAssembly export bundles for offline use" in its release notes. Measured 2026-11-06 on 0.25.2: a one-cell notebook
  exported to 48 MB, Pyodide, its lockfile and packages included, and run in headless Chrome with every host but the
  loopback address unresolvable, ran its cell in 4 s and asked no other host for anything. The notebook stays
  declined: no CKKS or TFHE wheel exists for Pyodide, which is the first condition.

### The checklist's pending rows, re-read: what was still live, three stale Hub files, and hpmpc on the GPU

A Round 82 walk (2026-10-30) left thirty-nine findings in the private checklist as pending. Re-read against main on
2026-11-06: twenty-six were fixed and the rows now say where; eleven were fixed in part and two not at all. What was
open is fixed here, except as listed at the end. `tests/test_r86_pending_rows.py` holds each part, and each group was
seen to fail with its old code put back.

- **The medical precision-recall curve named neither class.** It scores class 1, which BreastMNIST calls "normal,
  benign", while the Wisconsin charts on the same page call 1 malignant. The caption and the histogram legend take both
  names from the sample.
- **The medical student was drawn against ResNet-18 as like for like.** It reads $`14 \times 14`$ images and is a single
  convolution; the baseline reads $`28 \times 28`$. It has its own comparison caveat, which the published card does not print,
  so the card did not change.
- **`build_resnet()` defaulted to ImageNet weights** while the command line did not, and DATA_LICENSES named a
  `--from-scratch` flag that never existed.
- **The run log printed most lines as a bare "metric <stage>"**; a metric line gives the metric and its value. The QRNG
  line names its three SP 800-22 tests and its generator, and the SHAP bars say what each finance feature is, from the
  definitions the payload already shipped.
- **Four documents contradicted the code or themselves**: the roadmap called Art. 50(2) not applicable while its own
  later paragraph and the gap analysis said the download owes signed metadata; findings rested the GNN's exclusion on a
  2024 FHE result where the registry gives where the graph lives, and called the PRS unpublished on licence grounds;
  a datasets line still named PneumoniaMNIST as the full deployment's medical default.

**Three files on the Hub were stale, and were republished by the owner's choice (2026-11-06)**, data and card text only:
`satellite_comms.telemanom`'s sample said no FHE stage runs on the satellite page, which the page's CKKS check made false
(`32fa04c`); both OPS-SAT samples now say the split is stratified random, and both OPS-SAT cards and samples carry the
Zenodo dataset record beside the article (`e617798`, `8299705`). The record lived in two payload builders and not in
the registry, which every card and sample is built from; it lives in the registry now. Before upload every file was
compared with the pinned revision by the Hub's own digests, and only the intended files differed; after, each new
revision is head, its diff against the old one is those files, and its sample serves.

**hpmpc on the GPU (G3, the owner's choice: build and measure now).** `scripts/bench_hpmpc_gpu.sh` builds hpmpc (MIT) in a clone outside
the submodule, initialising only `nn/PIGEON` (flexNN, MIT) and never the unlicensed `nn/Pygeon`, compiles its CUTLASS
GEMM (v4.8.1, BSD-3-Clause) for `sm_120`, and times function 36, a secret-shared N x N matrix multiplication repeated
twenty times under the Trio protocol on loopback. The GPU is ahead from $`N = 1024`$: 6.9 times there, 19.5 at 2048 and 54.9
at 4096, 316 s against 5.75 s; below it a fixed cost of about 0.3 s decides (`docs/models-and-benchmarks.md`,
`docs/measurements/hpmpc-gpu-2026-11-06.json`). What measuring found:

- The benchmark's GPU branch calls `T::GEMM` with no `T` declared, at the pinned commit and at upstream's head, so it
  does not compile. The clone changes that one line to the benchmark's share type, `S`, and the script prints it.
- hpmpc's Makefile goes on after a compiler error and keeps the previous executable. The first GPU figures timed the
  matrix-multiplication test built before them, flat at about 0.2 s from $`N = 128`$ to 4096 with almost nothing sent, and
  were discarded; the script now checks every build for a compiler error and a fresh executable, and every run for the
  test's output.
- With the GPU hidden the benchmark still finishes, because it checks no result. The control is the correctness test,
  which passes with the GPU and whose matrix multiplication fails without it.
- A six-worker job of another project started mid-measurement and took the CPU figure at $`N = 1024`$ from 4.8 s to 8-10 s.
  Those runs were discarded, and the script waits for the 1-minute load to fall under 4 before each run and records it.
- CUTLASS 4.8.1's convolution header calls a function from problem-size headers it does not include, and the 16-bit
  convolution fails a static assertion. The convolution objects are not built; the measured path links the GEMM alone.

`scripts/build_gpu_mpc.sh`, which built hpmpc's CPU default inside the submodule, discarded its errors and reported a
GPU build, is removed.

**Left open:** the satellite relay still rounds the elevation to a whole degree, so its key can differ slightly from
the pass figure, which the panel says (QK49); MEGA's Table 16 re-read at the source (B1); and the private report's copy
of two documents (SW6 D10-D11, DC15).

### The CKKS student's decision curve, and the sources re-read on 2026-11-06

**The student's decision curve (the owner's choice: "Do it, republish the card").** The private-inference figure showed
that the decrypted student agrees with its plaintext self and said nothing about what its output is worth as a decision.
It now draws the student's net benefit across the same thresholds and at the same window's rate as the teacher's curve,
from the logits it decrypts on the 8,192 rows. A risk needs a map, and the student's record had none:

- **The map is fitted in the run that fits the student.** `student_calibration` in `scripts/train/finance_aml.py` fits
  Platt on the validation window and scores it on the test window, and the trainer writes it into the student's record.
  `scripts/finance_student_calibration.py` applied the same function to the published weights, checked by digest, after
  reproducing the record's 1,523,504 rows and minority-class F1 0.061394. Written by that script alone, the next
  retrain's record would have carried the old weights' map forward onto new logits, because `record_metrics` keeps a
  field the new payload lacks.
- **On the probability, as the teacher's.** Fitted first on the decision logit, the map was right for the figure and
  wrong for the model panel, which hands every published graph's probability to the same function once the config names
  the student. Refitted on $`q = \sigma(w^\top z + c)`$ with `on_logit` set, the decrypted route and the graph's
  float32 route read the same 4.57 per 10,000 at $`t = 0.01`$, as the measurement does.
- **Measured** (`docs/measurements/finance-student-decision-curve-2026-11-06.json`): the window lies inside the
  sample's 95% interval at all 43 thresholds, at most 1.02 standard errors away. Over the window the student is above
  the teacher up to $`t \approx 0.0067`$ and below treat-none from 0.033. Isotonic regression beats Platt on this
  student's Brier score and log-loss (0.00149696 and 0.00837343 against 0.00154002 and 0.00864886) and moves the curve
  by at most 0.96 per 10,000; Platt is kept so that the two curves differ by the model and not by the map, and the
  record says so in words derived from the numbers. The calibrated student's Brier skill against the base rate is
  $`-0.0124`$.
- **The cards print the map**, the formula in LaTeX and the numbers in a table the card gate checks against the record.
  The student's card is republished (pin `7ae5ada`; `README.md` is the only file that differs from the round's starting
  pin `641566e`). Reading it on the Hub found two defects no local check could see: the Hub typesets `$$...$$` and
  `\\(...\\)` before it parses the Markdown and prints a single-dollar span as raw text, so every inline formula showed
  its backslashes; and the map and its definitions on one line set 736 px in a 589 px column that does not scroll, so
  the clip constant ran off the card. The generator now converts inline spans and sets one equation per display block,
  the card test fails on either, and the published card was measured again: 11 typeset spans, no error, each display
  589 px wide. The teacher's card followed on the owner's choice (pin `ca36492`, `README.md` its only changed file,
  the same rendering checks on the Hub).

**The sources, re-read on 2026-11-06.**

- **MEGA v3, Table 16** (arXiv:2412.00241v3, AML Small HI): Multi-FraudGT $`75.81 \pm 0.75`$, MEGA-PNA $`74.01 \pm 1.55`$,
  MEGA-GenAgg $`74.48 \pm 0.84`$, Multi-PNA $`67.35 \pm 2.89`$ and GFP+XGBoost $`63.23 \pm 0.17`$, each as the
  registry, the cards and the trainer cite them. No change.
- **node-seal**: npm's newest is still 7.0.0 (2025-11-08), so the poster's pin stands.
- **Pyodide**: versioned by its Python since 314.0.0. The newest, 314.0.7 (2026-09-14, Python 3.14.2), ships 357
  packages, none of them CKKS, TFHE or MPC; on PyPI, TenSEAL 0.3.18, OpenFHE 1.6.1 and concrete-ml 1.9.0 publish no
  WebAssembly wheel. MPyC 0.11 is pure Python and micropip could install it, but its parties connect over TCP
  (`loop.create_connection` in `mpyc/runtime.py`) and its local parties start as subprocesses, neither of which a tab
  has. The notebook's first condition stays unmet.
- **OpenFHE**: 1.6.1 has a PyPI wheel (2026-10-27). The cap below 1.6 stays, with the condition its pin already states:
  a port of the bootstrap path tested on 1.6.
- **HEonGPU** v2.1.1 (2026-11-02) is the pin and the newest release; **CUTLASS** v4.8.1 is still the newest release;
  **hpmpc**'s master is one commit past the measured `155c935`, the log removal `DATA_LICENSES.md` records.
- **The private report.** DC15 and SW6 D10-D11, left open above, were already fixed in the private report's sources and
  its committed PDFs, and its own checks pass against the v0.85.0 release it describes. The PDFs name the tag and the
  repository, not a commit, so the history rewrite leaves them correct; they are rebuilt with the next release.

**QK49, the relay's elevation.** The relay section started at the pass section's elevation rounded to a whole degree,
49 against 48.9, and read 494.5 kbit for the Xinglong pass beside the pass section's 493.2 kbit. It now starts at the
pass section's own 48.9, and both rows are one simulation: 493,163.2 bits each, executed in
`tests/test_r86_relay_at_the_pass_elevation.py`, which also fails when the panel's start is rounded again. Its note
says which simulation it is instead of saying the two may differ.

### hpmpc's convolution on the GPU, checked before it is timed

**The owner's choice ("Measure it too").** The matrix-multiplication measurement above built only the GEMM object.
`scripts/bench_hpmpc_gpu.sh` now also measures one flexNN convolution layer, hpmpc's functions 33 to 35 (labelled
CryptGPU's figure 1 a to c in its source), on three paths: the CPU, `im2col` on the CPU with the GEMM on the GPU, and the
whole convolution on the GPU (`docs/measurements/hpmpc-gpu-conv-2026-11-06.json`; the table is in
`docs/models-and-benchmarks.md`). The deep layer, 512 channels under a $`3 \times 3`$ kernel, is 53.5 times faster with
the whole convolution on the GPU at $`n = 64`$ and ahead from $`n = 8`$; the batched one is slower on the GPU at every batch
from 8 to 512, because the layer calls the GPU once per image. Every path sends the same volume at the same size.

- **A convolution with no test got one before it was timed.** hpmpc tests its matrix multiplication (function 57) and
  not its convolution. The script inserts a check into function 33 for its own builds: small fixed integers through the
  secret-shared layer, revealed, against a plain convolution in the program and, as a sum, an independent NumPy one. All
  three paths reproduce its 576 outputs exactly; with the GPU hidden, neither GPU path does. It is taken out before any
  run is timed, and a timed run that prints it is refused. The test fails if the check is left in or if a hidden run
  reproduced the layer.
- **Three things upstream, worked around in the clone and recorded:** CUTLASS 4.8.1's convolution header misses two
  includes (compiled with `-include`); hpmpc's 16-bit convolution fails a CUTLASS static assertion (commented out, as
  upstream does the 8-bit one); and functions 33 and 34 do not compile with hpmpc's default `PRINT_TIMINGS 1`, because
  `print.hpp` declares the layer-statistics functions only for function 35 and above while flexNN calls one with no
  dependent argument (built with `PRINT_TIMINGS=0`; verified, function 35 builds with the default and 34 does not). The
  last is added to the issue draft the owner posts.
- **The refactor reproduces the record it extends.** Regenerated in report-only mode from the GEMM run's work directory,
  the matrix-multiplication record comes out byte-identical.

### The public history rewritten a second time, and OpenFHE on 1.6.1

**The rewrite (the owner's choice: "You do it via gh now").** The public repository was renamed
`QSMPC-QKD-QHE-AI-Hybrid-archive-20261106` and made private, and a new public repository took the original name, so the
old name's redirect stopped and the old SHAs left public view: the commit API answers 422 for them and the raw files
404. Pushed to it: `main` at `12bd8c6` and the tag `v0.85.0`, regenerated from the final `main` minutes before, with
the misspelt author name corrected in 591 commits and the companion demo's address replaced in the 10-24 to 10-30
versions. Read from outside after the push: 740 commits, the tree of `main` identical to the old `main`'s, the tag's
tree identical, no misspelt name in any commit. The release v0.85.0 was re-created from its saved notes with no asset.
This machine's working copy and the demo host's deploy tree were re-attached to the new history; the demo serves
`12bd8c6` from the same bundle as before. Pull request numbers start again at 1.

**OpenFHE 1.6.1 (the owner's choice: "Port to 1.6.1 now").** The cap below 1.6 is lifted to `openfhe>=1.6.1,<1.7`,
which still excludes 1.6.0 and its bootstrap defect (issue #1364).

- **The one call that broke.** The 1.6 bindings no longer export the `FHECKKSRNS` class, which is the AttributeError CI
  met on 2026-10-28; `GetBootstrapDepth` is now a static method of `CryptoContext` (openfhe-python v1.6.1.0,
  `src/lib/pke/fbt.cpp`, and its own bootstrapping example calls it there). For the level budget $`(3, 3)`$ and a
  uniform ternary secret it still returns 20.
- **Measured on 1.6.1** (`tests/_openfhe_bootstrap_probe.py` and the backend, four runs, ring dimension 65536): one
  bootstrap 6.2 to 7.7 s against 7.7 to 9.1 on 1.5.1, context and keys 1.7 to 1.8 s against 3.0, a level-22
  ciphertext refreshed to level 19 as before, and the largest error per run $`2.0 \times 10^{-3}`$ to
  $`3.8 \times 10^{-3}`$, 2.4 to 2.7 correct digits. In the backend table OpenFHE's 33-value dot product reads 15.31 ms
  against 41.63, twice, within 1 percent, the second run on a quiet machine.
- **The build script had two defects of its own**, both found by building: openfhe-python 1.6 asks CMake for pybind11
  2.12 or later where EL9 ships 2.10.4, and pybind11's `FindPython` reads `Python_EXECUTABLE`, not the
  `Python3_EXECUTABLE` the script set, so it built for the host's newest interpreter (`cpython-314`), installed that
  file beside the wheel's `cpython-312` one, and the venv went on loading the wheel's, which needs `GLIBCXX_3.4.32`.
  The script now installs pybind11 into the venv, sets both variables, and refuses an extension whose ABI suffix is not
  the venv's.

### The bundled papers' grants and the notebook, 3-D and WebGPU paths, re-read on 2026-11-06

- **Each of the seven tracked reference PDFs keeps its grant**, read at its source today: arXiv 2501.10083 CC0 1.0 and
  2508.15998 CC BY 4.0 (their abstract pages; arXiv's OAI-PMH host did not answer from this machine), the PRX article
  CC BY 4.0 under its new-format DOI `10.1103/k8wg-qmbh` (Crossref; the old-style DOI is not registered, so
  `DATA_LICENSES.md` now names this one), the Research Square preprint and the *Research Directions: Quantum
  Technologies* article CC BY 4.0 (Crossref), and IACR ePrint 2020/1454 and 2026/160 CC BY 4.0 (their pages). The four
  PDFs without a grant stay gitignored, and `tests/test_bundled_reference_pdfs_carry_a_grant.py` holds the set.
- **The notebook stays declined.** JupyterLite 0.8.7 with its Pyodide kernel 0.8.7 (2026-11-05) and marimo 0.25.2 run on
  Pyodide, and Pyodide 314.0.7 carries no CKKS, TFHE or MPC package; the first reopening condition is unmet.
- **The 3-D path stays declined**, because the project still has no genuinely three-dimensional data. pyvista 0.49.2,
  `@kitware/vtk-wasm` 3.0.6 and vtk.js 38.0.5 are current; vtk-wasm remains the dependency to reach for if that changes.
- **WebGPU ships in every major engine without a flag**: Chrome and Edge, Firefox 141, Safari 26, iOS Safari 26 and
  Chrome for Android 121 (MDN browser-compat-data 8.1.8, 2026-11-02). WebNN is still behind a flag in Chromium only, as
  the documents already say; the page enables WebLLM only where it detects an adapter.

### Five fact-checks of the public pages, and the first batch of their findings fixed (2026-11-06 to 11-07)

Five read-only reviews checked every public page against primary sources and the code: the four overview pages,
`/orchestration`, medical and telecom, finance and genomics, and satellite with its network tab. They returned 107
findings. Each one acted on here was re-checked against the code, and against its source wherever it cites one. Two
were narrower than reported: Bilgi et al. give no F1 for their encrypted model, only plaintext F1 and 99.25%
agreement, and the QKD Forensic Dataset's record does not say whether its samples are measured. Fixed in this batch:

- **What the cryptography protects.**
  - The 2PC argmax runs over scores the client has already decrypted, so the captions and the run log now say it
    measures the protocol's cost and hides nothing. The CKKS time is stated on its own.
  - The federated mask seeds come from X25519 alone, and Polytune's OT extension (KOS) runs over Chou-Orlandi base
    OTs on ristretto255 (`ot_core/mod.rs` at the pinned commit). Both are now labelled not post-quantum: in the
    threat model, the benchmark row's security model, the Value page and the flow captions, beside the PSI's existing
    label.
  - The canvas legend no longer calls every classical lane sealed.
  - The audit record's ML-DSA key is made for each run, so "verified: true" now says the record is unchanged, not
    who signed it.
  - The MCP sentence on Use cases matches Validations: one sealed, signed `tools/call` request, and no response.
- **Wrong statements.**
  - The Overview headline names the chain a run executes, and the QSMPC node label is now "PSI (OPRF, classical)".
  - The QOTP sketch is no longer listed as a protocol. The OPRF's assumption is One-More Gap CDH (RFC 9497, section
    7.2.1). The QCNN comparison now quotes its five-seed result, and Bermejo et al. are cited for what they show.
  - The satellite page does run a CKKS check, of the OPS-SAT student on 529 segments, and the tooltip now says so.
  - Gidney's runtime is 4.96 days against 8 hours, $`\approx 15\times`$. The two 2026 preprints (Cain et al.,
    arXiv:2603.28627; Babbush et al., arXiv:2603.28846) are added and labelled as estimates.
  - GDPR Art. 22 is scoped to decisions with legal or similarly significant effects. The QSDC verdict carries its
    conditions. The node-seal benchmark is in the past tense, at its 7.0.0 tag.
  - The OptiQKD optimiser is named after v1 of arXiv:2603.04192. v2, AML-QKD, uses a TCN forecaster and a PPO
    agent. The survey's $`+15`$-$`20\%`$ is one study's figure (Shingne et al.).
  - Lee et al. are cited in their IEEE Access version: 98.43% identical results, against the preprint's 98.67%.
  - Rate-1 FHE is "a rate arbitrarily close to 1":
    - Gentry and Halevi: $`1-\epsilon`$.
    - Brakerski, Doettling, Garg and Malavolta: $`1-o(1)`$.
  - The 5G-NIDD cross-station accuracies are 78.2-78.9% and 57.2-81.6% (Wang, Fok and Thing, Tables V and VI).
  - The GNN card's target is Multi-PNA+EU's own $`68.16 \pm 2.65`$ (Egressy et al., AAAI 2024, Table 2).
- **Figures the page computed or labelled wrong.**
  - The student card printed the teacher's calibration comparison. It now prints each record's own
    `why_not_isotonic`.
  - "16384 class scores" counted a bias-only class. The figure and its metric now count the 8,192 scores CKKS
    evaluated.
  - The asymptotic key rate is renamed `skr_asymptotic_bit_s`, with the finite key's rate beside it.
  - The QRNG names the raw draws its tests run on, reports the extractor's own yield, and states that SP 800-90B needs
    $`10^{6}`$ raw samples (section 3.1.1) and that the most-common-value estimate stands alone only for IID sources
    (section 6.1).
  - The XAI driver carries its sign. The federated accuracy says when its rows are a 50/50 draw. The teacher's
    accuracy shows the majority-class 0.9985 beside it.
  - The telecom AUC-PR note reads 0.9931 as 94.5% of the way from chance to perfect, since a 0.875 base rate caps
    lift at $`1/0.875 = 1.143\times`$.
  - The genomics variant note states both divergence rates: 31 of 108 at or above the median weight, and 26 of 69
    below it. It no longer says the larger weights "move a score". The ancestry gap is no longer attributed to allele
    frequency as if measured.
- **The finance test window runs past the data.**
  - HI-Small holds September 1-10, 2022 (IBM's dataset card). The dataset's creator explains, on Kaggle (discussion
    427517), that the later rows let laundering patterns complete.
  - `scripts/measure_finance_test_window_tail.py` first checks both published models by digest and against their
    recorded F1, then scores them with and without those rows. The 1,108 rows of September 11-18 hold 655 of the
    window's 2,321 positives (28.2%).
  - Without them:

    | | with the rows | without them |
    |---|---|---|
    | Base rate | 0.152% | 0.109% |
    | Teacher F1 | 0.1519 | 0.1387 |
    | Teacher AUPRC | 0.1233 | 0.1030 |
    | Student F1 | 0.0614 | 0.0473 |

  - The published 60/20/20 split's test set carries the same rows.
  - The figures are in `docs/measurements/finance-test-window-tail-2026-11-06.json`. The dataset notes, which every
    finance card prints, and the finance chart's split note state them. `tests/test_r86_finance_tail.py` holds both
    texts to the measurement; it was seeded with a drifted figure and failed.

Not fixed here, and why:

- **Need a measurement.**
  - Telecom: score the forest binary, on the quantum models' own splits.
  - Satellite: rewrite Telemanom's thresholding (per window, EWMA-smoothed, sequence-level pruning) and re-score.
- **Need a record or a published file regenerated.**
  - Texts in `models/metrics.json` written at training time.
  - The medical student's `weights.json` note.
  - The PaySim `night_tx` clock caveat.
- **Need the owner's approval for a Hugging Face republish.** These cards print registry text that changed:
  - the two finance cards (the dataset notes);
  - `telecom_ids.nidd` (its baseline source);
  - and, not yet changed: `medical_fl.student`'s title, "FHE-feasible diagnostic CNN", should read
    "CKKS-evaluable BreastMNIST CNN student", since MedMNIST states its data is not for clinical use. It is
    the card's title, and a test holds the card to its published README, so it changes with the republish.

### The telecom quantum comparison, made like for like (2026-11-07)

The record compared the quantum models with the forest by macro F1 and called it "the same 8-class problem". It was
not, in two ways:

- **Labels.** Both quantum models are binary, attack against normal, so their macro F1 averages two classes. The
  forest's averages eight.
- **Draws.** Each quantum model trains on its own smaller draw, `generate(120, 42)` for the QNN and
  `generate(60, 42)` for the kernel SVC. The forest trains on `generate(300, 42)`.

The QNN predicts "attack" for every row. On its split, where 7 of 8 test rows are attacks, its accuracy, attack F1 and
macro F1 are exactly the constant predictor's: $`7/8`$, $`14/15`$ and $`7/15`$.
`scripts/measure_telecom_quantum_like_for_like.py` first re-fits the kernel SVC to its recorded figures and confirms
that the QNN's are the constant predictor's. Only then does it score, on each quantum model's own split and labels:

| split | test rows | quantum model | forest, trained binary | forest, 8 classes read binary | constant "attack" |
|---|---|---|---|---|---|
| QNN's | 240 | 0.4667 | 0.9903 | 0.9906 | 0.4667 |
| kernel SVC's | 120 | 0.8316 | 1.0000 | 1.0000 | 0.4667 |

All figures are binary macro F1.

The verdict, `quantum_beats_classical: false`, survives on this basis. The record carries the comparison as
`quantum_comparison_like_for_like`, written through `record_metrics` without retraining. `telecom_ids.py` makes the
same comparison through `classical_on_quantum_split` in `qml_ids/detector.py`, so a retrain cannot bring the old one
back.

Updated to match:

- the model panel's verdict row, which states each split's pair and says the 8-class figure is not the comparator;
- the card's note, `docs/findings.md`, `references/REFERENCES.md`, `references/model-choice-vs-2026-practice.md` and
  the detector's docstring. Two of these gave the wrong mechanism, "the six classes they never attempt" and a floor
  of zero on six classes.

`tests/test_r86_telecom_like_for_like.py` holds the record and the note to the measurement. It was seeded with a
drifted figure, and it failed.

Also fixed on the telecom page:

- The run log names the in-tab model as classical. It read "QML-IDS (client, softmax ...".
- `ids_train_per_class` is now `ids_generated_per_class`, with the rows actually trained on beside it.
- The SHAP provenance names the contrast it attributes: the predicted class against the mean of the other seven,
  not one-vs-rest.
- The quantum-comparison label reports the CKKS student's class where one exists.

Still open:

- Whether the SHAP bars explain the class the page reports above them. The page has to be read after a run to settle
  it.
- The card now needs the owner's republish: `telecom_ids.qml` prints its notes and record.

### Six Hub cards republished with their corrected text (2026-11-07)

The owner chose to republish every card whose text the registry had moved: "All six". The six cards are the two
finance cards, `telecom_ids.qml`, `telecom_ids.nidd`, `medical_fl.resnet50` and `medical_fl.student`. The first four
changed on this branch: the test-window tail, the like-for-like comparison and the 5G-NIDD range.
`medical_fl.resnet50`'s ceiling wording had lagged since an earlier round. `medical_fl.student`'s title, "FHE-feasible
diagnostic CNN", is now "CKKS-evaluable BreastMNIST CNN student", since MedMNIST states its data is not for clinical
use.

`scripts/publish_hf.py --public` pushed each one and recorded its revision:

| model | old pin | new pin |
|---|---|---|
| `finance_aml.gbm` | `ca36492` | `536fbda` |
| `finance_aml.student` | `7ae5ada` | `ac6dd51` |
| `telecom_ids.qml` | `4765882` | `233d49c` |
| `telecom_ids.nidd` | `6da6df7` | `73b1320` |
| `medical_fl.resnet50` | `fba434b` | `cb700cf` |
| `medical_fl.student` | `3544be3` | `273ddb8` |

Checked on the Hub afterwards:

- Between each old revision and its new one, only `README.md` differs. Every other file's LFS digest or blob id is
  unchanged, so no weights moved.
- The card each new revision serves equals the repository's README byte for byte.

The two finance decision-curve records name the revision they measured, and `scripts/measure_decision_curve.py`
regenerated them for the new pins. They reproduced exactly: only the pin, the run date and a timing changed.

Still open: the medical student's `weights.json` note still says its ReLU and argmax run under MPC. That note is part
of the weights file, which this republish left byte-identical.

### The satellite pages' text, against the satellite fact-check (2026-11-07)

Each fix below was checked against its primary source or the code:

- **Network tab.**
  - The Khmelev et al. comparison set the model's key against their FINAL key, 310,400 bits, which is the key after
    a detector-mismatch analysis this model does not run. The like-for-like key is the 629,000 bits from before it.
    The table and the sentence now compare with that: 1.38 times, where they said 2.80.
  - The relay row counted pass pairs for Liao et al.'s 100 kB on one basis. It said the asymptotic count, 2, was one
    "no finite block distils", which is false on both bases, the convention Liao counted in, where the finite count
    is also 2. The row now shows both. `web/scripts/check_relay_pass_pairs.mjs` checks the both-bases count against
    the page's own computation; seeded with the wrong count, it fails.
  - The rest of the tab:
    - Lim et al. key X and estimate from Z; the tab had the bases the other way round.
    - The eclipse-only rule for the links is Vergoossen et al.'s own (sections 2.2 and 2.3), not this page's
      assumption.
    - The weather is Liao et al.'s attribution of the scatter, not a measurement here.
    - The 6.8 h wait is a minimum: in Liao et al.'s run the stations' passes fell on different nights.
- **The use-case footer** said "in this tab only the argmax runs as MPC" on every page, including satellite and
  telecom, which run no 2PC. It now renders on finance, medical and genomics only, and says the argmax runs over
  decrypted scores and hides nothing.
- **Registry.**
  - The Telemanom card is titled for what it is: one model over the six channels, as Telemanom-ESA, not one per
    channel.
  - The OPS-SAT student's slots are 16 times its padded feature map, not orders of magnitude more.
  - The OPS-SAT ceiling is the best AUC PR found, not "no higher number" of any kind.
  - The OPS-SAT payload has 18 features plus each segment's sampling rate, not 19 features. Its demo regression is
    fitted offline by the payload script, and `scripts/data/build_heldout_payloads.py` regenerated it: only the
    provenance changed.

The Telemanom detector itself is being re-implemented and retrained on ESA-ADB's own split, as the owner chose. It is
recorded separately, and nothing here changes the published model.

### Round 86, 2026-11-07 to 2026-11-08: what merged, and the audit of the planning records

**What merged since the second rewrite** (pull-request numbers restart at 1 there; each line is the merge's own description).

| PR | What it did |
|---|---|
| #1 | The OpenFHE backend moves to 1.6.1 |
| #2 | The first batch of the five read-only fact-checks of the public pages: about 45 findings that change no published artefact |
| #3 | The telecom quantum comparison made like for like |
| #4 | Six Hub cards republished with their corrected text, and their pins recorded |
| #5 | The satellite pages' text corrected against the satellite fact-check |
| #6 | The satellite forecaster retrained by ESA-ADB's Telemanom-ESA recipe at 30 s and scored by ESA-ADB's rules |
| #7 | The forecaster's third reading: no floor, a step flagged where at least k of the six channels flag it, k chosen on the validation months |
| #8 | A new satellite CKKS student, six dot products over the last 8 rows (294 parameters), replacing the logistic student that scored 0 on the test half |
| #9 | Six satellite claims corrected at their sources, and the student published |
| #10 | The student's CKKS runs in a Web Worker; samples are written at float32 precision; Khmelev et al.'s session is counted from the 28 degrees where their tracking started |
| #11 | Two wording fixes on the satellite page |
| #12 | The medical fact-check: the student's note, the timing row split into the student and the regression, the malignant class's own precision-recall curve, the int8 reason, the IID caveat |
| #13 | About 150 corrections from the audit of the planning records: claims that outlived their code, dead surfaces, the citation of arXiv:2501.10083, and three new gates |
| #14 | The medical CNN student runs under MPC on one held-out image per run: CKKS linear layers, ReLUs and the argmax in garbled circuits, average pooling on shares |
| #15 | Twenty-three claims and papers read at source, the audit's last open rows closed, and each medical AUC given its interval |
| #16 | A PSI among three to five banks under MPC on the finance page, WebM export of a run, and the planned items the audit found unbuilt settled |
| #17 | A CycloneDX 1.7 CBOM on the Validations page and SBOMs in CI, the weak gates the audit named tightened and seeded, and the type scale |
| #18 | A DeFi lending page: a simulated market and a private liquidation check, the margin under CKKS and its sign in a garbled circuit, across a pool of Web Workers |
| #19 | The lending check's key moved to a separate key holder by default, on the 2026 sources read at origin, with the bilateral arrangement kept as a mode |
| #20 | The 5G-NIDD model refitted without a column that named the attack session's file and without the 281,529 flows the published file holds twice under contradictory labels, with its ceiling, a cross-base-station measurement and the rows as published recorded, and a 2D plot of its own |
| #21 | Window statistics from the raw 5G-NIDD captures measured across base stations, and an assessment of Python walkthroughs for the demo, both as research |
| #22 | A Python walkthrough at `/walkthrough/`, served entirely from the demo's own origin |
| #23 | The satellite's telemetry goes by one-way quasi-QSDC from a pre-shared key pool where two-way QSDC cannot close, with both bounds and published measurements plotted against loss |
| #24 | The audit's remaining items: labelled rows on the model cards, the QCNN's tree property as a test, a watch on Polytune upstream, the GPU lock, a matched local liboqs, and the plain-text formulas |
| #25 | Every model file the browser fetches from the Hub is checked against a SHA-256 recorded for its pin, and refused if it differs |
| #26 | The trained QCNN can run with its input under CKKS, as a linear form over its encoding's Pauli products; classical surrogate comparators; each page draws its circuit from the code that runs it |
| #27 | One published finance MLP on 111 per-account and per-transaction features, under CKKS and garbled circuits on the page; the full deployment's finance tiers are that model; the local gate cannot test a stale build |
| #28 | Each page shows a figure of the kind a reviewer expects beside its model: laundering patterns and the scored transaction's neighbourhood as graphs on finance, occlusion sensitivity on medical, a locus plot on genomics, the confusion matrix on telecom |
| #29 | Labels that overprinted inside closed disclosures, found by a walk of the deployed pages with every disclosure open, fixed; the layout scan now opens every disclosure before it measures |
| #30 | The dependency table gives each Python dependency's locked version and its release date; the README's images retaken from the deployed site, the DeFi page's added |
| #31 | The full deployment's Grafana dashboard reads what ran: millisecond latency buckets, the first run drawn, QBER empty until a QKD stage reports, the benchmark per backend and measured rows only |
| #32 | The trained QCNN's held-out figure is re-scored in the tab over its trainer's own test rows, in a run and from a button on the circuit card, and equals the record on every page |
| #33 | The finance teacher and student on 114 inputs, a compact GNN under CKKS and garbled circuits distilled from IBM's Multi-PNA+EU on the same windows, the four models published with every card, sample and calibration note read against its own model |
| #34 | The medical page's encrypted CNN student reads a held-out image; three cards name the baselines they compete with; the full deployment's federated CNN leaves its one-class answer and its log sets accuracy against the majority, the balanced accuracy, the AUC and each hospital alone; BreastMNIST's duplicates measured |
| #35 | Every published evaluation sample carries a per-row record and the page compares every row; the telecom CKKS student published with a graph built from its weights; four change notices corrected; the bundled student copies held to their pinned files |
| #36 | The medical page federates four real hospitals, FLamby's Fed-Heart-Disease on UCI Heart Disease: each alone, FedAvg under the pairwise masks and pooled, twinned in Python to the last digit, shown as the whole matrix with both comparisons counted; the published medical cases and the plan recorded; PR #35 walked on the deployed site; a WebGPU option says "checking" until its probe answers |
| #37 | The medical page aggregates its federation five ways on request, in a Web Worker: the masks, CKKS with one shared key as NVIDIA FLARE does it, and threshold CKKS at 16 and 40 bits and threshold BGV at 128 on Lattigo compiled to WebAssembly; BGV equals the masks to the bit; a defect in Lattigo's sampler found, avoided and reported as tuneinsight/lattigo#596; PR #36 walked on the deployed site |
| #38 | Differential privacy where NIST SP 800-226 and the literature say it fits: the medical federation per patient (a record-level arm, distributed discrete Gaussian inside the masks, epsilon 8 to 1, delta $`10^{-6}`$) and the genomics pooled count per person (epsilon chosen on the page, delta $`10^{-5}`$); an exact sampler with a Python twin; each other page states why it has none; the medical key points corrected to the four-hospital federation |
| #39 | Small fixes and records: SEAL's newest release in the node-seal drift note (4.7.2), iDASH 2026 held rather than scheduled, the declines recorded with what would reopen each, a Round 43 heading and a PR #24 pointer in the log, HF2's condition in this register, PR #37 walked on the deployed site. Then DP inside threshold BGV: the medical comparison's sixth row (the record-level arm at epsilon 1, every step's sum under BGV equal to the masks', `npm run check:fed-agg`), the genomics card's threshold sum, the finance count as it would be published (epsilon 1, delta $`10^{-8}`$), the medical rows' composed epsilon (9.56) on the page, twins in `tests/test_r86_dp_twin.py`, and two LaTeX commands repaired with a guard against control characters in math spans |
| #40 | Published figures beside this computation on every use-case page, with a verdict rule for each row (`web/src/lib/publishedComparisons.ts`); every published model's re-scoring in a table, not only the selected one's; per-card CSV and JSON and one results file per run, from an allowlist, whose ML-DSA record verifies from the file (the record had kept 12 bytes of its signature); the Models section in tabs with an overview; deltas printed as $`10^{-6}`$ |
| #41 | The QKD control plane splits a relayed key over two node-disjoint relay paths on request (two relays, two VIRT associations, the key their XOR), each relay seeing only its own path's key; an XOR's budget is the smaller path's in both controllers' `allocate` and the GS QKD 014 key count, where both summed; `tests/test_r86_qkd_two_path_split.py`. Also: the comparison table names the metric each re-scoring used (an unnamed accuracy sat beside an AUC row on the deployed page), and the log records PR #40 on the deployed site |
| #42 | The threshold module draws each share's flooding itself, uniform on [-F, F], sized from the analytic worst case of the aggregate's noise ($`2^{22.26}`$ for four parties) over a whole share: 16, 40 and 128 bits hold as printed, with per-key figures beside them; BGV in a 200-bit Q within the HE standard's post-quantum table and certain to decrypt; Go tests for the bound, the sizing and the uniformity; `npm run check:fed-agg` for the figures; the CBOM's parameter sets |
| #43 | The DeFi page's committee, an option beside Carol: three members with Shamir shares of a collective BGV key on Lattigo v6.2.0, any two of whom re-encrypt each masked margin to Carol by a flooded public-key switch ($`f = 189`$ for 128 bits a share), once per ciphertext, with the pool's fresh encryption of zero keeping each second component new; the sign of the margin modulo a 50-bit $`t`$ in a new 648-gate garbled circuit; the borrower's ciphertexts and Carol's record signed and sealed as in Carol's custody; Go and crate tests, `npm run check:lending-private`, the CBOM's parameter set |
| #44 | The medical page's chest X-ray federation on NIH ChestX-ray14 (Effusion), trained offline: four simulated hospitals by AP share, FedAvg 0.805 against pooled 0.812 and each hospital alone, a PA-only model, ConvNeXt-atto once, the view in the scores among negatives, an untrained-network probe baseline, and the maps against NIH's 153 Effusion boxes with Zhang et al.'s baselines; the preparation and the analysis tested without the data; the card from a recorded file; NIH's attribution in DATA_LICENSES |
| #45 | Records only: the log's entries for PRs #43 and #44 on the deployed site (each bundle checked three ways, the committee's run and Carol's custody on the DeFi page, the chest X-ray card on the medical page), and the development notes' CBOM count, 24 since PR #43 added the committee |
| #46 | The medical page's heart-sound federation on the PhysioNet/CinC Challenge 2016 data, trained offline: each of six sources held out in turn, pooled and FedAvg, three seeds; held-out AUROC 0.321 to 0.728 pooled and 0.242 to 0.740 federated against 0.961 on a random split, below 0.5 on some sources; the preparation and the analysis tested without the data; the card from a recorded file; ODC-By 1.0 and the citations in DATA_LICENSES; then, held for generalisation, the same study with each mel band's mean removed (`--band-mean`): mean held-out AUROC 0.554 to 0.599 pooled and 0.477 to 0.530 under FedAvg, up on c and d, down on b, e and f, which the card names beside an explanation of the inverted e from its collection (Liu et al. 2016) |
| #47 | The DP rows convert concentrated DP by Canonne, Kamath and Steinke's Renyi conversion, minimised over the order by the same golden-section steps in `qsh.ai.dp` and `clientDp.ts` and capped by the simple bound: the same epsilon with 7 to 21 percent less noise (finance variance 38 to 30; the medical row at epsilon 1 from 37.8 to 32.0 gradient units and 0.706 to 0.718 over 20 draws); the four medical rows together 9.56 to 9.75; the twin test keeps variances and draws equal and epsilons to $`10^{-12}`$ |
| #48 | Murmur detection on CirCor under DP, the person as the unit (70 people under two patient IDs joined): logistic heads on frozen PANNs CNN14 or heart-sound-CNN features under central DP-SGD, a central full-batch Gaussian and four sites' distributed discrete Gaussian, rates and thresholds chosen on a PhysioNet 2016 stand-in (0.835 to 0.777 at epsilon 8 to 1, central, PANNs) beside CirCor-validation tuning, a failed stand-in, Papernot and Steinke's accounted search and objective perturbation; the threshold's collapse under DP stated; the card from a recorded file; CirCor and PANNs credited in DATA_LICENSES |
| #49 | The chest X-ray FedAvg ResNet-18 checked and exported for the Hub, and uploaded to a private repository only: the owner's six pre-upload checks on this machine (`scripts/data/check_cxr_preupload.py`: the archives against their manifest, every PNG decoded, flagged and likely inverted films, the test split's shift, seven resamplers, calibration over three seeds, heads on the frozen features), the ONNX export through the shared gate (`scripts/train/export_cxr_fedavg.py`: float32 and int8, both scored over the whole test split), the registry entry the card is generated from, with no Hub repository until the owner approves the card; NIH's terms read at NIH's own folder (FAQ question 4) and `DATA_LICENSES.md` corrected; with the owner's choice, a features graph (the 512 pooled features, float32 and int8, `features_report.json`) and a 16-film evaluation sample of the test split, four per class and view, which the int8 graph classifies 10 of at the operating point; the card says the page does not run the model while its repository is not public |
| #50 | A run's timeline and who holds what: the recorded log folded to a position (`runTimeline.ts`), back, forward and scrub under the canvas (`TimelineBar`), each stage's messages and holdings with the sizes it measured and hex only for what is public (`PartyLedger`), and a finished run's GIF and WebM drawn by replaying the log; the same messages as a sequence diagram drawn by the page (SVG) and offered as Mermaid text, Mermaid itself not loaded (5.1 MB of chunks, ELK among them); `tests/test_r86_run_timeline.py` holds the replay to the run's final metrics, the sequence text to the ledger, and keeps the session key out of the log |
| #51 | The satellite page's VUS-PR beside the event-wise F0.5, computed with TSB-AD 1.5's own code on the published forecaster's scores (0.556 at TSB-AD's buffer rule, 97 steps; shuffled 0.0093, random walk 0.0078; point-wise AP 0.904; no buffer 0.292; 1,000 thresholds 0.622), and the OPS-SAT classifier's boundary as a slice through the test medoid, kept by the rule fixed beforehand (85 near segments, 97.6% agreement); `scripts/measure_satellite_vus_pr.py`, `scripts/measure_satellite_boundary.py`, two cards, `references/satellite-vus-pr-and-boundary.md` |
| #52 | The npm packages' notices travel with the page: `vite.config.ts` traces every bundled module, the workers' included, to its package and writes 51 packages' declared licence and licence text to `/licenses/js-bundle.txt` (four without a licence file take theirs from their repositories, said so), linked from the sidebar; `check_js_notices.mjs` in both pipelines; SEAL 4.1.2's sampling bound read in its source |
| #53 | Evidence under every encrypted-agreement scatter: Bland and Altman's difference against mean with the bias and the 1.96 SD limits, and each row's precision in bits as Lattigo counts it (`agreementStats.ts`, held to numpy); the medical DP card's privacy-utility chart from a recorded 20-draw sweep of the page's own `fedHeartDp` (`scripts/measure_fedheart_dp_sweep.py`, two draws rerun exactly by its test), the run's own row marked against the band |
| #54 | The chest X-ray model public on the Hub with the owner's approval: `Daemons-Q/qsh-medical-cxr14-fedavg-resnet18` at c4287b8 (the card re-rendered for a public page), seven files pinned by SHA-256 against the local ones, the registry naming the repository, the counts and the licence note updated; the medical page re-scores its 16 films on every run |
| #55 | Split inference on a chest X-ray: the public model's features graph runs on one of its 16 published films in the tab, only the 512 features are encrypted, and the network's own last layer is evaluated on them under CKKS (`encryptedLinear`, unchanged); the layer exported from the published weights and checked against the pinned graphs on all 16 films (`scripts/export_cxr_head.py`); film 9 in Chrome: 192 ms backbone, 52 ms CKKS, logit within $`1.2 \times 10^{-9}`$; the card republished with its split paragraph as revision 88f4f96 on the owner's approval, the pins' digests unchanged |
| #56 | Records PRs #49 to #54 on the deployed site (bundle `index-J8JJSd0J.js` checked three ways, every page walked). Four items of the owner's list of 2026-11-13: the value page links the WAMO paper by its DOI (Wang et al., The Web Conference 2026; Crossref and the abstract re-read), and the folded rows and the regulatory clock's source links are at least 24 px tall (WCAG 2.2 SC 2.5.8), measured at 390 px; the clock's FAR row re-checked in the Federal Register, none as of 2026-11-15; both Caddyfiles send Cache-Control, an existing hashed asset kept a year and the shell, data and 404s revalidated, read from a real Caddy |
| #57 | The finance canvas draws the PSI among banks under MPC as its banks (one lane per bank into one garbled circuit), not as the secure sum's seven parties, with the canvas gate holding the count; the README's twelve images retaken and read for faults; the deploy of #55 and #56 recorded (bundle `index-BngVCAF0.js` three ways, cache headers, split inference on four films, the medical re-scoring at 88f4f96) |
| #58 | The documents' numbers in scientific notation as inline math, the owner's choice of 2026-11-15: 492 numbers in 13 GitHub-rendered documents, the verification records included; code, quotations, blockquotes, URLs and the Hub cards left as they were, an upper-case E never read as an exponent (export-control numbers such as 9E515 kept), a range written as two numbers. Merged as 0681277; no deploy, since no file under web/ changed |
| #59 | The BFV exactness test sets its coefficient modulus, 43 + 43 + 44 + 44 = 174 bits, where TenSEAL's default for $`N = 8192`$ was SEAL's 218 bits, past the 2018 HE standard's post-quantum table (202) and the 2024 guidelines' table (214, Bossuat et al., IACR CiC 1(4), Table 5.2); `TestModulusIsWithinTheQuantumTable` holds every Lattigo aggregation setting at most 202 bits, from the primes `Open` generates (`ckks-demo` and `ckks-l40` 120.0000, `bgv-128` 199.9773). Opened by another session on 2026-11-18, taken into this round on the owner's choice with main merged in, #69's register row and a log entry. Merged as 1c41831; no deploy of the site, since no file under web/ changed |
| #60 | The validations page's IKEv2 card counts the CAVP cases alone in its "CAVP SP 800-135 cases" row: 6/6, where it read 7/7 by also counting RFC 5903 section 8.1's ECP-256 example, which has its own row; `allPassed` still requires both, and `check:netkeys` holds the runner's count to its own (on the old module it fails on that check alone: "runner 7/7, this script 6/6") |
| #61 | The finance page's IBM tab: IBM's official Multi-PNA+EU (IBM/Multi-GNN at `252b025`, Apache-2.0; Egressy et al., AAAI 2024) on this project's windows under two protocols, five seeds each, both published on the Hub (`qsh-finance-aml-gnn` at `b01fba64`, `qsh-finance-aml-gnn-causal` at `d8b27ed2`) with their BatchNorm statistics recomputed on the fit window, since IBM's loop never calls `model.eval()`. The causal protocol's time input was chosen from five seeds each of `lag` and `drop` (mean logged validation F1 0.6175 against 0.5977), and the card states that plain batches of 2,048 put 654 of the test window's 2,321 laundering transfers beyond anything training saw. The two students were re-distilled and republished (`60642a20`, `69e4fb7c`). `torch.export` had written node stack traces holding this machine's home directory into seven published medical graphs: the exporter drops node metadata, the publish step refuses a file holding the home directory, and the seven were stripped (outputs bit-identical) and republished with history kept (`3ee6e722`, `0d682eda`, `dff90e80`). The IBM specs follow the page's own finance models, so the default model and the card's headline stay gradient boosting's; the published-model stage scores a graph sample; the transaction drawings stand on a fan, no line within 13 px of an account it does not join. Merged as 6e850d6; deployed on 2026-11-19 to the temporary host that serves the public names through the usual host's maintenance (`index-DsXacjtg.js`), every page walked there (log, 2026-11-19); the usual host follows after its maintenance |
| #62 | The npm audit lets one advisory through, on a stated path and until a date: GHSA-fc5q-39xc-vjpf (CVE-2026-112366), a ReDoS in picomatch through 4.0.7 when the caller supplies the glob, which GitHub reviewed on 2026-11-17 with no patched version and which failed every project using vite since. The owner chose a dated exception in its own PR after a fact-check: no picomatch release fixes it, Snyk revoked its entry as disputed by the maintainer, vite closed its report (vitejs/vite#24131) as a false positive, a withdrawal was requested from the CNA, and npm's suggested vite 6.2.7 falls in twelve advisories that name vite up to 6.4.3. `scripts/npm_audit_ignore.json` names it with its reason, its path (picomatch through fdir, tinyglobby and vite), what reopens it and 2026-12-18; `scripts/npm_audit_filter.mjs` lets it through only within those terms, and the advisory test checks each failure path. Merged as cff06c5; no deploy, since no file under web/ changed |
| #63 | Records PR #61 on the deployed site: merged main deployed from a git checkout to the temporary host that serves the public names through the usual host's maintenance (bundle `index-DsXacjtg.js`, the same through the public name and a pinned resolve), every page walked in Chrome with no console error, and a finding for the move back: a browser kept an open HTTP/2 connection to the old host for minutes after every resolver had moved (checklist DP18). Also the IBM training README's two corrections: the linear time encoder's finding as Chung et al. (TMLR 2025) state it, and IBM/Multi-GNN#18, an open PR, cloning the shared port tensor. Merged as e48cfea; no deploy, since no file under web/ changed |
| #64 | The night's re-check, done the next morning: GitHub withdrew GHSA-fc5q-39xc-vjpf on 2026-11-18 at 15:38 UTC, an hour after #62 let it through, and `npm audit` reports nothing; the exception is removed and the mechanism kept (the filter reads another ignore file through `NPM_AUDIT_IGNORE`, its tests run on the historical entry, and a test checks the advisory would fail the audit again if republished). Also corrected: composite ML-DSA for X.509 is RFC 10073 (Proposed Standard, November 2026), which `docs/crypto-agility.md` called a draft; FIPS 206 and FIPS 207 still have no CSRC page; the npm, Python and Rust audits pass. Merged as bb2294b; no deploy, since no file under web/ changed |
| #65 | `scripts/deploy_demo.sh` reads the box it deployed through a resolve pinned to the box's own address (from `ssh -G`, or `QSH_DEMO_ADDRESS`), fails on that read without printing the address, and reports the public name as DNS resolves it beside it, as a note when another machine answers it: during the 2026-11-19 move between hosts a check through the public URL alone would have described the temporary host for a deploy to the usual one (checklist DP18). A test runs the script on stubbed `ssh` and `curl` through each case. Also #64's register row. Merged as 6ed5507; no deploy of the site, since no file under web/ changed |
| #67 | A fully encrypted medical student: a square-activation BreastMNIST CNN (convolution, batch norm folded, $`x^2`$, average pool, dense) runs end to end under CKKS on the medical page with no layer decrypted, in its own node-seal context (`web/src/lib/clientFHESquare.ts` and its worker; `clientFHE.ts` unchanged for the poster), under either of two parameter sets. Pre-registered before any run, with an addendum for set A2: over five seeds AUC $`0.8435 \pm 0.0198`$ against $`0.8182 \pm 0.0045`$ for the published student's architecture; set A ($`N = 8192`$, $`2^{30}`$) failed the pre-registered $`10^{-3}`$ and is recorded as failed; A2 (202 bits, $`2^{34}`$) and B ($`N = 16384`$) pass. Published on the owner's approval as `Daemons-Q/qsh-medical-breastmnist-ckks-square-student` (eighteen models pinned). Also #68's register row. Merged as 32ae78c after the public names had moved; deployed to the new host by the standard command, bundle `index-DdHnc4YV.js`, and read live (checklist PI51) |
| #68 | The walkthrough's export no longer downloads ruff itself. marimo 0.25.2 runs `uv tool run --from ruff==0.15.18` under a fixed 120 s timeout, so uv fetched ruff from PyPI mid-build with no hash, and on the first deploy to the new host a slow IPv4 path to PyPI failed the image build (2026-11-19 23:47 JST). `walkthroughs/ruff.lock` pins it with 18 sha256, the image downloads it first and the export runs uv offline; `MARIMO_RUFF` makes `--check` fail on a marimo bump until it is read again (checklist DP19). Also the local gate's walkthrough step builds a new venv each run, since the ten-day /tmp clean-up had half emptied the old one, and #65's register row. Merged as ec5776e; deployed to the new host by the standard command, the image unchanged because the walkthrough came out byte-identical |
| #69 | Records only: the demo on its new host (the owner's choice of 2026-11-19; the deploy script's pinned read, both hosts' headers and bytes compared, a headless Chrome walk pinned to the new host before the names moved, every resolver on the new host by 00:46 JST, the live read; checklist DP18), the fully encrypted medical student read live under A2 and B (PI51), and #67's register row. Merged as fdd5123; no deploy of the site, since no file under web/ changed |
| #70 | Security headers and an enforced Content-Security-Policy (the owner's choice): HSTS for a year (this host only), nosniff, a referrer policy; the app's policy allows scripts and workers from this site with wasm compilation and fetches to this site and to Hugging Face, the walkthrough its own under /walkthrough/; both Caddyfiles and web/public/_headers. web/scripts/check_csp.mjs and ci_local step 8b walk every page under the web image's own Caddy. The policy found a third-party runtime: a WebGPU run loaded ONNX Runtime from cdn.jsdelivr.net; both callers now load it from this site (web/src/lib/ortSameOrigin.ts). Merged as 187be53 and deployed; the live site walked under its policy. The agent panel's Transformers.js engine then failed under it (a blob: import), fixed in the next PR |
| #71 | The agent panel's Transformers.js engine runs under the Content-Security-Policy: right after #70 went live it failed on a blob: import of ONNX Runtime's module (Transformers.js 4.3.1 imports the .mjs it is given from a blob: URL, and the policy allows no blob: script); the asyncify build now names only its wasm, since ONNX Runtime's bundle holds the module, and a test fails if the .mjs is named again. Merged as 3393e48 and deployed; live in a browser with WebGPU, both agent engines ran with no CSP report (a buffered ReportingObserver), and so did /, /validations and /walkthrough/ |
| #72 | The finance page's IBM tab gains F1 by the receiving account's in-degree, in SALT-GNN's six bins (Losavio et al., arXiv:2607.10131): IBM's Multi-PNA+EU and Multi-GIN+EU under IBM's protocol and the causal one, five seeds each, the degree counted over every transfer or up to the batch end, at each run's validation threshold or at 0.5, with 95% bootstrap intervals, and SALT-GNN's Table 2 beside it for reference. Computed offline by scripts/research/finance_degree_f1.py into docs/measurements/finance-degree-f1-2026-11-20.json and served byte for byte as web/public/data/finance/degree-f1.json (CDLA-Sharing-1.0, its credit and change note). Merged as b09b641 and deployed (bundle `index-Bqkn2RpW.js`); on the deployed site every cell equalled the record under all six settings, so did the 24 hover intervals of each and the paper's rows, with no CSP report. It loaded only once within 6000 px of the window, which a 621 px tall window did not reach on opening the tab; the next pull request loads it when the tab is shown |
| #73 | The Content-Security-Policy walk in GitHub CI (offline, every page and run, under the web image's Caddy and Caddyfile; a policy without 'wasm-unsafe-eval' must fail it, on WebAssembly, in CI and in scripts/ci_local.sh step 8b), the security headers asserted on every deploy through the pinned resolve, a Report-Only candidate (the app's policy with style-src 'self'), no Server header from the image's Caddy, the Report-Only-first rule in docs/deployment.md, the degree table loading when the IBM tab is shown, and the genomics test's harness resolving any ?url import. Merged as 69838aa and deployed (bundle `index-BvWI9GhZ.js`); the deploy's own check passed on the box. On the deployed site the walk passed all 13 pages, every run finished, no violation, and the candidate's whole list was the three style attributes of index.html's loading placeholder on each of the 12 app pages; in the owner's Chrome, 677 px tall, the degree table loaded on opening the tab without a scroll, fetched once, and the only reports were those three, report-only |
| #74 | The loading placeholder's four style attributes are four classes in web/public/placeholder.css, linked from <head> before the entry chunk, so the Report-Only candidate (the app's policy with style-src 'self') reports nothing; Caddy's error responses (a missing file's 404) carry the six static headers and no Server header, through handle_errors, with the same empty body; the deploy reads a missing file's 404 for them. Merged as 4bc4459 and deployed (the entry bundle unchanged, `index-BvWI9GhZ.js`); the deploy's own checks passed on the box. On the deployed site: index.html with no style attribute and /placeholder.css served, a missing file's 404 empty with the six headers and no Server, and the CSP walk passed all 13 pages with every run finished, no violation and nothing from the candidate. In the owner's Chrome both agent engines ran under the candidate on WebGPU, distilGPT-2 through Transformers.js and SmolLM2-360M through WebLLM, with no report, enforced or report-only |
| #75 | The Python walkthrough on an origin of its own, on one setting (QSH_WALKTHROUGH_ORIGIN, the owner's choice after a CSP sandbox left it blank): that host gets the walkthrough at its root and nothing of the app, and /walkthrough/ elsewhere answers 301 there under the app's policy; the policy matchers are complements; the deploy, GitHub CI and the local gate check the split, and the CSP walk's offline rules reach 127.0.0.1. Merged as 37119ea and deployed with `QSH_WALKTHROUGH_ORIGIN` set to the walkthrough's own name, after the front proxy's site for that name went back from the interim redirect to forwarding; the deploy's split checks passed on the box. From outside: the new name's root serves the walkthrough under its policy with no Report-Only header, an app page there is a 404, and the app's /walkthrough/ answers 301 to it, query kept, under the app's policy. In the owner's Chrome the app's /walkthrough/ landed on the new origin: cross-origin isolated, storage its own, 4482 characters rendered as before, no traceback, no CSP report. The CSP walk on the deployed site passed all 13 pages, the walkthrough through the 301 |
| #76 | style-src 'self' enforced in the app's policy, under the owner's Report-Only-first rule: the candidate had reported nothing on the deployed site's walk and under both agent engines once #74 moved the placeholder's styles; no Report-Only header remains, and the deploy requires none while the Caddyfile sets none. Merged as e9eef73 and deployed; the deploy's checks passed on the box (both policies, no Report-Only header, the static headers, a missing file's 404, the walkthrough on its own origin). On the deployed site the app's policy read `style-src 'self'` with no Report-Only header, the CSP walk passed all 13 pages with every run finished and no violation, and in the owner's Chrome both agent engines ran on WebGPU under the enforced policy (distilGPT-2 through Transformers.js, 1757 ms; SmolLM2-360M through WebLLM, 2057 ms) with no report |
| #77 | The patch round: the web image's Caddy base 2.11.8 to 2.11.9, pinned by Docker Hub's index digest (its fixes, a 2.11.8 PHP regression, FastCGI issues and go-jose for GHSA-mgcc-cww5-fp2q, did not reach QSH's static Caddy on Linux), vite ~6.4.5 to ~6.4.6 in web/ and the net-bench prototype (one fix, escaping ids when resolving virtual modules), and #76's records. Merged as 14dcaf6 and deployed; the deploy's checks passed on the box, the running container reported Caddy v2.11.9, the bundle was unchanged (`index-BvWI9GhZ.js`), and the CSP walk on the deployed site passed all 13 pages with no violation |
| #78 | The live audit's findings: the CBOM's CKKS identifier, which stopped mid-phrase, completed and every HE parameter set it names held to the HE Standard v1.1's 128-bit tables; a QCNN weights file requested by width only where one ships; the walkthrough link's sentence after the notebook moved to its own name; the telecom note's quotation of arXiv:2512.05069's withdrawal restored to the note's own words; and #77's records. Merged as 3025341 and deployed; the deploy's checks passed on the box (bundle `index-74vbtZED.js`). On the deployed site finance, medical and telecom requested only their default weights file (200) and telecom at 7 wires `qcnn_weights_q7.json` (200, 7 wires and 98 angles), the CBOM served the full CKKS identifier, the telecom page carried the corrected quotation in every tab and the old one in none, and the CSP walk passed every page, worker and run with no violation. The two telecom cards were republished on the owner's approval, README only (`18123b2f`, `a32e7a49`), and pinned in the next PR |
| #79 | The lending check on Zama's FHEVM, modelled and cited, running nothing of Zama's: a second canvas view (six steps, each badged "modelled", the run's counts once it has them) and a card after the private check (eight rows, each FHEVM cell linked to its Zama page, read 2026-11-21); one check restated as $`c_1 w_1 + c_2 w_2 < d\,I`$ at $`1{,}403{,}000`$ HCU on 64-bit integers by Zama's table; the lending page added to the text-layout scan, whose first pass found two cut-off axis titles, now centred; the two telecom cards' new pins; #78's records. Merged as 37efacb and deployed; the deploy's checks passed on the box (bundle `index-BIYazPZ7.js`). On the deployed site the view and the card read as built (after a run of 5 checks, 7,015,000 HCU and 1 of 5 liquidatable), the page contacted only the demo's own host, the axis titles sat inside their charts and the scan passed in Noto and DejaVu Sans, the telecom page named the new revisions and re-scored both models (600 rows each, PASS), and the CSP walk passed every page, worker and run |
| #80 | The research sweep of August to November 2026, each source read at origin on 2026-11-21: `/value`'s card of Shor's cost lists the four 2026 estimates, each under its own hardware assumptions (Webster et al., Cain et al., Babbush et al., Pappalardo et al.); the telecom note names the nearest published task, seven BB84 attacks and a normal channel (arXiv:2608.04047), and QF-LOG's fall from 0.82 to 0.56 under shifted parameters; `/value`'s prior-art table lists the published split of the medical student (Safhire, TMLR; a genomic foundation model); `references/research-sweep-2026-11.md` records what was read and why each is or is not cited; the telecom cards republished, README only, and pinned. Merged as 71dd8d4 and deployed; the deploy's checks passed on the box (bundle `index-C-GZhrkH.js`). On the deployed site the three `/value` changes and the telecom note read as written, the telecom tabs named the new revisions and re-scored both models (600 rows each, PASS), and the CSP walk passed every page, worker and run |
| #81 | Every file the site ships has a licence class and a register row: `satellite/boundary.json`, which shipped OPS-SAT-AD test segments with no licence fields, carries CC BY 4.0's licence, link, credit and note of changes, as `scripts/measure_satellite_boundary.py` now writes them; the ESA-ADB VUS-PR card and the UCI Heart Disease DP band credit their corpora (where to download, the citation, the licence); eight shipped files gained rows of their own in `DATA_LICENSES.md`; a test takes its files from `git ls-files web/public/data` and holds each to its class (rows, aggregates, fitted weights), seeded with the boundary as it shipped; every corpus licence re-read at its source on 2026-11-21 matched section 1. Merged as 6c69baa and deployed; the deploy's checks passed on the box (bundle `index-C-GZhrkH.js`, unchanged, since no web source changed). On the deployed site the three files were byte-identical to main and carried their new fields, the satellite and medical pages ran with their boundary, VUS-PR and DP-sweep cards drawn and no load failure, and the CSP walk passed every page, worker and run |
| #82 | README.md and the ten documents in docs/ checked against the code, the registry, `models/metrics.json` and the recorded measurements: of 118 candidates from four read-only reviews, each checked at the code or the record, all but four corrected (figures that moved with retraining, statements Round 86 overtook, claims wider than the code, and quickstarts that failed); README gained the DeFi use case, the walkthrough, the CI and audit jobs and every top-level folder; ISO/IEC 28033-3 and -4 recorded under publication (iso.org, 2026-11-22); three README images retaken; and `python -m qsh.orchestration.pipeline`, which stopped with a `NameError` on its default use case, fixed, with a test that holds every module's `__main__` guard to its end. Merged as 78b7dc5 and deployed; the deploy's checks passed on the box (bundle `index-C-GZhrkH.js`, unchanged, since no web source changed), and the CSP walk passed every page, worker and run |
| #83 | The full deployment local by default, the owner's choice: every port `docker/docker-compose.yml` publishes binds to `QSH_BIND_ADDRESS`, 127.0.0.1 unless set, and `api/host_guard.py`, outermost in the API, answers 400 to a `Host` outside `QSH_ALLOWED_HOSTS` and 403 to a foreign or `null` `Origin`, on HTTP and WebSocket handshakes (the MCP specification's defence against DNS rebinding, revision 2026-07-28; Docker's "Publishing container ports is insecure by default"); a test holds both, seeded with the old mapping and with the guard removed; #82's register row and live read. Merged as a5f7f7c and deployed; the deploy's checks passed on the box (bundle `index-C-GZhrkH.js`, unchanged: the public demo runs neither the compose file nor the API), and the CSP walk passed every page, worker and run |
| #84 | references/ checked against the code and at the sources: 198 arXiv IDs and 74 DOIs looked up (one wrong DOI corrected, Egressy et al. `10.1609/aaai.v38i10.29069`; two corrections noted; arXiv:2603.26907's v3 recorded); four read-only reviews of the 35 notes and REFERENCES.md, 117 candidates each checked before an edit, the dated records given dated updates and the pinned preregistrations untouched; FIPS 203's failure rates repaired where the 2026-11-15 conversion had put the decimal outside the exponent; the DP conversion's saving recomputed from `qsh.ai.dp`, 7 to 21 percent, in four places; `<Z0>` made math so it renders; main merged in after #83, with #83's row and live read. Merged as c187826 and deployed; the deploy's checks passed on the box (bundle `index-C-GZhrkH.js`, unchanged: its one code change is a comment), and the CSP walk passed every page, worker and run |
| #85 | The ResNet-18 card's seed spread measured on the configuration that ships, the owner's choice: seven runs from random initialisation give $`0.8761 \pm 0.0218`$, and only the published seed, 42, reaches the 0.901 baseline (`docs/measurements/medical-resnet18-seeds-2026-11-22.json`), so the published comparison's verdict follows its rule to "differs"; the card republished README-only on the owner's approval (`156aa7353495`) and pinned. CI's text-layout check then failed the medical page on the new verdict's badge, white on `--danger` at 3.03:1; the badge draws `#03070f` (6.66:1), and `tests/test_r86_state_badges_meet_text_contrast.py` holds every state badge from the stylesheet. Merged as bf28967 on the owner's approval (CI 8 of 8, the local gate passed on d071bfa) and deployed: bundle `index-B6bupnnu.js`, the deploy's checks passed, the medical page carries the seven-run text on every model tab and the "differs" badge at 6.66:1, and the CSP walk passed every page, worker and run |
| #87 | The licence register checked at each source on 2026-11-22: every licence it states holds; its own bookkeeping corrected (18 published repos, 10 teachers and 6 encrypted students; the ResNet-18 paragraph; HEonGPU 11 commits past v2.1.1, 20,000 GPU decodes of one ciphertext bitwise identical, the pin kept at the release; the MCP filesystem server 2.2.0); the 2026-11-08 QKD-capture correction carried to six places it had missed; the finance corpus sentence names what was checked (Elliptic, Elliptic2 and BABD-13 under CC BY-NC-ND 4.0, XBlock's set with no licence, a GPL 3 corporate set), with the six finance cards republished README-only on the owner's approval and their pins moved; the two decision-curve records moved to the new revisions without re-measuring, every file they read byte-identical at both; SECURITY.md (private vulnerability reporting, acknowledged within 7 days) and CONTRIBUTING.md; the striped run badges drawn as a ring, text at 11.17:1; the ONNX Runtime notice from the Internet Archive's copy of its licence. Merged as b23a14c on the owner's approval (CI 8 of 8, the local gate on 08d81af) and deployed: bundle `index-DYOUPQXi.js`. Live: the finance page names the six new revisions and neither old pin, the bundle's notices cite the archived licence with its read date, the served `qcnn_weights_q7.json` carries the correction, and the stylesheet draws the striped ring. |
| #86 | Every page ends with the site footer (`SiteFooter.tsx`): the source repository and its licence, the models' Hub page, the version, the organisation's page, that QKD and QSDC are simulated, and the pages' review date; `tests/test_r86_page_footer.py`. Merged as 172ebf5 on the owner's approval (CI 8 of 8; the local gate passed on cb5cf62, the branch with #87's head merged in, whose tree 9f0429a kept after merging main) and deployed: bundle `index-B7UEX40n.js`. Live in Chrome on all eleven routes and the not-found page: the footer is `<main>`'s last element on each, with the same text and its three links. |
| #88 | The privacy audits' CPU phase, the owner's choice of 2026-11-22: the DP-SGD accountant within 1 percent of dp_accounting's RDP and never below its PLD; LiRA and RMIA over 64 shadow models on OPS-SAT and the telecom forest, RMIA matching ML Privacy Meter's; the BreastMNIST students with the published teacher held fixed (LiRA AUC 0.611 and 0.617); the heart federation through the page's Python twin (FedAvg LiRA AUC 0.504, and at $`\varepsilon = 1`$ every measured rate under $`\mathrm{TPR} \le e^{\varepsilon}\,\mathrm{FPR} + \delta`$); every OPS-SAT record recovered from the published preprocessing mean; no attack on the heart models inferring sex better than imputation with the same knowledge; the one-run DP audit (Steinke, Nasr and Jagielski) with every DP arm under its accountant's epsilon and two seeded bugs caught. A real-data check of the finance pipeline on BitcoinHeist (UCI 526, CC BY 4.0), split by time: minority-class F1 0.069 and AUPRC 0.039 at a base rate of 0.026, and the student's 64 scores under CKKS within $`1.1 \times 10^{-6}`$ of its clear ones. #87's and #86's register rows. Merged as e2f8dd0 on the owner's approval (CI 8 of 8, the local gate on 63439f3) and deployed: bundle `index-B7UEX40n.js`, unchanged, since nothing #88 changed is served. Live in Chrome: the Validations page loads that bundle, and the footer is `<main>`'s last element. |
| #89 | Differential privacy read as odds and as a test: the tab's ledger composes every release it makes about the same people (rho added, converted once), and each DP card shows the odds factor $`e^{\varepsilon}`$ and the exact bound $`\min\left(1,\ e^{\varepsilon}\alpha + \delta,\ 1 - e^{-\varepsilon}(1 - \delta - \alpha)\right)`$ at $`\alpha = 0.05`$; where the noise is added (central, local, distributed); the heart page's risk line; the square student's CKKS ladder and a BFV noise budget spent one multiplication at a time; the QRNG's two SP 800-90B health tests and BB84 pulse by pulse, live on the telecom page; #88's register row. Merged as c838689 on the owner's approval (CI 8 of 8, the local gate on 548139f) and deployed: bundle `index-Dd7Al-OM.js`. Live: genomics one run $`\varepsilon = 1.00`$, two runs 1.46 (odds 4.31, 21.5 percent at 1 in 20); the ladder under A2 4 primes and 150 bits, then 116, 82 and 48; the BFV budget 146, 114, 81, 48, 15, 0 with the fifth decryption wrong; each injected QRNG fault trips its own test and a restart clears it; BB84 QBER 0.81 percent without Eve (model 1.00) and 12.39 percent with Eve on half the pulses (model 13.25), each model inside its Wilson interval. |
| #90 | One combined PR, as the owner asked so that PRs, merges and deploys stay few. Dependencies past their advisories (golang.org/x/crypto 0.59.0, x/sys 0.50.0, rustix 1.1.6) and OSV-Scanner v2.7.1 over all nine lockfiles in CI, two exceptions recorded; cyclonedx-bom 9.0.0. The hybrid combiner described by its form: in the form of SP 800-227 s4.6.2's two-step combiner, over the s4.6.3 transcript, not validated. The CBOM read against NIST IR 8547 (final, October 2026) on a chosen date, each asset with the table or section it rests on and the hybrid by both parts, with the served file's SHA-256 against the build's and Markdown and CSV downloads; checked in the tab against the CycloneDX 1.7 schema by Ajv 8.20.0, compiled ahead of time (464 KB, 59 KB gzipped, loaded with the panel); its graph live: a run of the checks with a replay, the years 2026 to 2037, selection, five broken copies. In CI: sbom-utility v1.0.1's rules, sbom-tools 0.4.0 beside the page (12 agree, 3 reviewed differences, 9 without a verdict), sbomqs 2.1.3's scores and cdxgen 13.8.0's report. The GPU privacy audits: BreastMNIST's whole pipeline (the teacher's LiRA AUC 0.770), gradient inversion on the chest X-ray model (median SSIM 0.215 and 0.170, below a flat grey image), BitcoinTemporalGraph's entity types (booster 0.614, one-hop GNN 0.570, the same network without neighbours 0.470; a selection rule changed once, disclosed). #89's register row. Merged as 2da9bf1 on the owner's approval (all 17 checks; the local gate on 9b83924, OSV and the SBOM tools run) and deployed: bundle `index-P2Py_ipU.js`. Live: the panel's counts, dates, digest and "valid"; a run of 29 events; all five broken copies refused; the new combiner wording on the handshake card and in a finance run's log; the layout scan on the public site passing on every page, after runs, in this machine's system font and in DejaVu Sans. |
| #91 | One batch, as the owner asked: the SBOMs' metadata made reproducible (the commit's time, a serial number derived from the content, the supplier and the BOM's manufacturer, the lifecycle phase); the web SBOM's components carrying each package's SHA-512 from `web/package-lock.json`, checked against cyclonedx-npm's distribution hashes (151 agreeing); the Python SBOM's licences read in the `python` job from the environment it installs with hashes; the Go modules' zip SHA-256 as `go mod download` verified them against `go.sum`; version 0.86.0 in the package, the web package and the CBOM; #66, the prior-art re-run of 2026-11-19, merged in with its commits (the value page's browser row names a teaching demo outside peer review, beside the Safhire row); stale records corrected (the deploy runbook and the README's workflow deploy only merged `main`; ML-KEM in IKEv2 and the FAR line re-read on 2026-11-23; the gate removes the walkthrough's venv); the Polytune watch reads the API's responses from files, since the compare past the pin outgrew Linux's 131,072-byte limit on one string; #90's register row. Merged as 8df02bd on the owner's approval (all 17 checks; the local gate on 3a431bf) and deployed: bundle `index-DCoc07o1.js`; tagged v0.86.0 on the owner's approval, with its release. Live in the real Chrome on 2026-11-24: the footer reads v0.86.0 on all twelve routes, the not-found page included, and no CSP violation is reported on any, the six use-case pages after a full run; the re-scoring table lists five models on medical and five on finance, each PASS and each matching its log line; the value page's two prior-art rows; the network-keys card and the regulatory clock dated 2026-11-23. |
| #66 | The prior-art re-run of 2026-11-19, held for the owner's review: outside peer review, a browser teaching demo (crypto-lab-ckks-lab, 2026) runs a two-layer network on its own toy CKKS, now named on the value page, in `docs/use-cases.md` and in `references/REFERENCES.md`. Merged into #91's branch with its commits, so #91's merge closed it (GitHub records it merged at 2026-11-23T15:06Z); its live read is #91's. |
| #92 | One batch, as the owner asked: the BFV meter at the HomomorphicEncryption.org standard's post-quantum bound ($`40 + 40 + 40 + 41 + 41 = 202`$ bits at $`N = 8192`$, where SEAL's default is 218) and the CBOM's 25th asset, `crypto/bfv`; telecom's class taken by a garbled-circuit argmax on the shares of its CKKS-masked scores, as the finance MLP's; four plots (the square student's parameter sets, error against time; finance's AUPRC against encrypted cost; every satellite forecast's decrypted-minus-plaintext difference; all 16 chest X-ray films through the split); the 12 px type floor on the collapsed sidebar's badge and the CBOM's year strip; records re-read; the AI Act gap analysis's date from certificate transparency (the demo's name first certified 2026-06-27); the README's screenshots; #91's and #66's rows. The daily Polytune watch failed on its CI: upstream's d0921018 rewrote `*v = *v << 1` as `*v <<= 1` in the portable transpose, the same assignment in wide 1.7.1, so the pin stays and the watch passes that file only at the version read. Merged as af5c4e2 on the owner's approval (all CI checks; the local gate on 28b6dcb, 45 checks) and deployed: bundle `index-De-FfASr.js`. Live in the real Chrome on 2026-11-24: no CSP report on any of the twelve routes; the four plots after runs (finance in 32.8 s, satellite's 8,640 forecasts in 21.0 s in a Web Worker, 16 films in 5.1 s); the BFV ladder 133, 101, 68, 36, 3 and 0 bits, the fifth decryption wrong; telecom's class from the garbled circuit, as in the clear. Found there and fixed on round86-batch4: a tab point on the sets plot's axis floor, the films plot's uneven ticks, six sentences still saying telecom runs no 2PC and its canvas drawing neither half, the collapsed rail's 10 px labels, and, from the layout scan at 375 px in DejaVu Sans, the genomics locus plot's 18 over 19. |
| #93 | One batch, as the owner asked, so that PRs, merges and deploys stay few: the 3D nodule student on LIDC-IDRI, pre-registered before any image was fetched with an addendum before any model was trained, every file of the 883 series checked against TCIA's MD5 and each series against its ImageCount (the training patients' 522 series twice, after a part-naming bug let the HU cubes overwrite their crops), teachers out of fold (3D ResNet-18 0.874, TotalSegmentator size 0.786, CT-FM probe 0.641), test AUC square $`0.907 \pm 0.009`$ against the ReLU control's $`0.882 \pm 0.027`$, every test crop under CKKS within $`3.2 \times 10^{-5}`$, and its card on the medical page; membership inference against the 3D students with the teacher held fixed and through the whole pipeline, members drawn by patient; the privacy audits on the Validations page; the satellite QCNNs on OPS-SAT-AD and ESA-ADB, pre-registered, the classical surrogate leading on both, their circuit drawn from the shipped weights and their tree network under CKKS one row a slot; F7, a fully encrypted finance student, pre-registered and not adopted (mean test AUPRC 0.500 against the control's 0.549), every test row under CKKS within $`3.1 \times 10^{-6}`$; the published IBM GNN's calibration from the probabilities its record was scored from; the square student's batches on a pool of Web Workers; the CBOM's gaps (WebLLM's digests, the square students' sets, the tree network's set, the OPRF suite); the box's host names out of five tracked places; the footer's review date; and, after CI on a5d4275 failed two satellite tests that need what CI lacks, the exporter's check taking the rows from the shipped files where the corpora are absent (and still failing on a changed figure) and the tree harness stubbing the MPC wasm it never calls. Merged as 223d5ea on the owner's approval (all 12 CI checks and the local gate's 45 on 991f4ed; the gate's 45 on a5d4275 before the CI fix) and deployed: bundle `index-CCgpufSK.js`, no Server or Via header. Live in the real Chrome on 2026-11-25: a 3D crop under A2 within $`2.1 \times 10^{-5}`$ of the plaintext logits in 1.9 s in a Web Worker ($`3.1 \times 10^{-5}`$ on a second run with fresh keys), the same decision; the 156-image square run in four Web Workers at once, 156 of 156 decisions unchanged in 3.8 s; the privacy card's 3D studies as recorded; the satellite circuits drawn from each corpus's weights and the tree network on 529 OPS-SAT-AD and 8,192 ESA-ADB rows within $`5.9 \times 10^{-8}`$, no decision changed; DeFi's canvas holding every label; no POST in the runs' network log, no CSP report, no console error. |
| #94 | One batch, on the owner's choices of 2026-11-25: #93's row; the published IBM GNN's calibration in its own record, so the finance model card and the Hub card show it (the card alone republished, `efbea6a`); the 3D nodule student on the Hub (registry entry, LIDC-IDRI under CC BY 3.0 with TCIA's citations, a generated card, the twelve crops as its sample; uploaded private and made public on approval, `f44b3c6`; nineteen public repos, their files pinned); F7b, pre-registered before its seeds were trained and adopted under A2 only (mean test AUPRC 0.500 against the linear student's 0.184; every test row under CKKS within $`4.2 \times 10^{-6}`$; one block in a browser Web Worker in 17.4 s under A2 and 35.6 s under B against 30 s); and, on the owner's choice after the result, the square network in place of the linear student on the finance page: the private-inference figure and its decision curve (a map fitted after the run, labelled so), the accuracy-against-cost plot, and the pipeline's transaction, now an AMLworld test-window row, under CKKS in a Web Worker, with the garbled-circuit argmax over its decrypted logits and exact quadratic Shapley values with each input's definition; the finance QCNN reads a PaySim row of its own and says so. The local gate's 45 and all 12 CI checks passed on c805d54. Merged as 0e678e9 on the owner's approval and deployed: bundle `index-DgDqJxH8.js`, no Server or Via header. Live in the real Chrome on 2026-11-25: a finance run in 58 s; the figure's 8,192 rows in two A2 blocks (228 input ciphertexts) in two Web Workers in 17.3 s, within $`2.65 \times 10^{-6}`$ of the plaintext logits, no decision changed; the pipeline's transaction, AMLworld test row 1,857 of 8,192, under CKKS in 17.2 s, the garbled-circuit argmax agreeing (944,619 bytes) and its exact quadratic Shapley values with each input's definition; the decision curve drawn, the cost plot pricing the network, the QCNN's PaySim row stated; the finance model card's GNN block with its Platt map and the Hub card's calibration section; the medical page's model list linking the 3D student's public repo; only GET requests, no CSP report, no console error. |
| #95 | A small batch ahead of the rest of batch 6, on the owner's choice of 2026-11-25 to publish the corrections first: #94's register row; the finance blurb, which still said the scored rows were PaySim with four columns after #94 had moved the encrypted transaction to an AMLworld row through the square network (the agent's miss, found live), now names what the browser scores and what the full deployment scores, each half held to its file by a test; the lending model's text says which of Aave V3's close-factor rules it models (the USD 2,000 and USD 1,000 rules of `LiquidationLogic.sol` at v3.7.0 are not), and the garbled circuit's range is stated and checked (every simulated margin inside $`2^{15}`$ thousand stable units; largest 197,254 of 32,768,000); and the real-data notes for genomics, telecom, satellite and DeFi, read at source. The local gate's 46 steps and all 12 CI checks passed on 253cf23. Merged as aa964d8 on the owner's approval and deployed: bundle `index-BgwuH1XN.js`, the security headers as the Caddyfile sends them. Live in the real Chrome on 2026-11-26: the finance page reads the new text and not the old, no console error, every resource from the site's own origin. |
| #96 | The rest of batch 6, on the owner's choices of 2026-11-25 and 2026-11-26, every experiment pre-registered before any figure: #95's register row; the satellite forecaster's threshold comparison on the page and Jinan-1's measured pass (the pre-registered windows failed, the post-hoc check labelled as such); 5G-NIDD's student under CKKS and its two base stations federated, the model public on the Hub; genomics read against each person's own super-population with PGS000783 (PGS000072 retired and kept) and the 3D-divergence predictor D1 short of its criterion, so the page shows nothing from it; tensor-network checks of the medical, telecom and satellite QCNNs; the finance QCNN on AMLworld, seed 6 of a pre-registered comparison, with the comparison card beside it. After the owner's panels of 2026-11-26: the genomics cut is added after decryption in both tiers, so no evaluator holds a person's super-population, and `web/src/lib/clientFHE.ts` is main's bytes again, pinned by the poster-freeze test until the notice; the licence audit's findings are fixed at their sources (the 5G-NIDD weights under CC BY 4.0 with their credit, the federated `weights.json` re-uploaded alone, 2d62298 to c17d719; the World Health Organization credited for PGS000783; D1's, Jinan-1's and UCI Heart Disease's credits); and `scripts/ci_local.sh` gained an opt-in parallel mode (its first run, 37 minutes against 75). Merged as 1685519, a merge commit of 2f131e7, whose 12 CI runs were green and whose tree equals the merge's; deployed with `--return-to-main` (bundle `index-Cyv9LxeL.js`) and walked in the owner's Chrome: the genomics log's cut after decryption and its 30 of 30 flags, the finance data line, comparison card and QCNN (F1 0.5095, re-scored 0.5304 on the page's sample), the federated telecom model fetched at c17d719 through the digest check, and the satellite and medical credits |
| #97 | Batch seven, on the owner's choice of 2026-11-26: #96's register row; the register's Aave V3 row read at source (the current contracts under the Business Source License 1.1 with an Additional Use Grant, MIT on 2027-03-06 at the latest; the original core MIT since 2023-01-27 at the latest; the read block's date and the address book's MIT licence and commit); the published-figure table draws a reason of 120 characters or more once and points to it from a later row that repeats it, the downloads keeping every row whole; `references/model-choice-vs-2026-practice.md` re-checked on 2026-11-26 for the two models #96 published, each source read at origin (the 3D square student equivalent in method without a direct peer; the federated 5G-NIDD detector ahead of the 5G-NIDD papers in cryptography but not of the window's threshold aggregation, and a simplification in model); and the threat model's secure-aggregation row covers telecom and states that with two clients the masks hide an update from the aggregator only. Its local gate ran in the parallel mode (37 minutes). Merged as 024acbf, a merge commit of 7be9276, whose 12 CI runs were green and whose tree equals the merge's; deployed with `--return-to-main` (bundle `index-BC022cEO.js`) and walked in the owner's Chrome: telecom's student row points to the QKD-attack forest's row, whose reason is drawn once; finance's seven reasons all differ; and a scan of all six use-case pages finds no other long sentence repeated within a page but telecom's 5G-NIDD credit, once in each Models entry that uses the corpus |
| #98 | Batch eight, on the owner's choices of 2026-11-27: #97's register row; each page's published fp32 graphs on WebGPU beside WASM (CS23: every value within $`10^{-3}`$ and no decision changed beyond a near tie, int8 graphs as their pinned fp32 twins, `ai.onnx.ml` graphs listed as not comparable, the WebGPU session opened with WebGPU alone); the published re-score test running again (PI25, 16 pinned graphs fetched and checked); four pre-registered results, each held to its record by a test: the 3D nodule student at each step (MS29), the Jinan-1 pass's second analysis (MS28, neither rule changes anything), the DeFi QCNN on Aave v3 (QC54, MS30: both criteria hold, validation beside test, the inputs checked as prior history; seed 19, shown open, no Hub upload), and 5G-NIDD over eight Dirichlet clients (MS31: C1 not met, C2 +0.0358); the 33-citation fact-check's corrections; the 5G-NIDD split's limits on two cards after a re-check at the sources (MS32); D1 v2's port check, code only. Local gate green on 81e14a2 (15:42 to 16:20); CI green on both runs; merged as 51eae6d (its tree that of the green head), deployed the same day (box on `main` at 51eae6d, bundle `index-slUcbxMQ.js`, the security headers and the walkthrough's origin checked by the script); walked in the owner's Chrome, cache-busted, no console error: the 11 comparable graphs within tolerance with no decision changed, the DeFi re-score 0.0803 in 20 ms, the 3D, Jinan-1 and eight-client sections, and the two 5G-NIDD notes (the CKKS card's after a run); the DeFi re-score's equal-case sentence read as a fragment and is reworded in the next batch |
| #99 | Batch nine, on the owner's choices of 2026-11-27: #98's register row; the 5G-NIDD models re-run under leakage-aware protocols as pre-registered before any fit (MS33; `references/telecom-nidd-clean-protocols-preregistration.md`, 76680fd, frozen; one record, `docs/measurements/telecom-nidd-clean-protocols-2026-11-27.json`): the single-feature check first (no input flagged on any split), then the teacher (five seeds; 0.9972 on the shipped split, 0.9957 and 0.903 across stations, 0.9923 on a time split per capture file, 0.9619 on LEAF's rule), the CKKS student, the two-station federation on the time split (0.9860, within 0.007 of pooling), a square MLP (0.964 from station 2 to station 1), arm 2's CKKS re-check (the script lacked it until 104ad48; 0 of 2,048 decisions differ, $`2.2 \times 10^{-7}`$) and a cross-testbed check on NetsLab-5GORAN-IDD (macro-F1 0.178 and 0.256), shown on a card of their own on the telecom page; the four fixes from #98's walk (README's WebGPU clause, the DeFi re-score sentence, the Jinan-1 doc paragraph, NetsLab's register row); the telecom student's masked-view check made robust after it failed the first gate by chance (1 in about 810 rows; now 1 in about $`2 \times 10^{7}`$). Local gate green on 67ac8fe (19:37 to 20:14; the first run, on 104ad48, failed only that check); CI green on both runs; merged as 10a0a68 (its tree that of the green head), deployed the same day (box on `main` at 10a0a68, bundle `index-B0ULlY_1.js`, the security headers and the walkthrough's origin checked by the script); walked in the owner's Chrome, cache-busted, no console error: the re-run's card with its ten rows and six computed sentences, the federation card's pointer to it, no horizontal scroll at the window's width or at 375 px; a run of the telecom page, 8 of 8 stages and 172 events in 21.1 s, re-scored all four published telecom models against their records (600, 16,379, 600 and 2,048 rows) and showed the CKKS card's split sentence; and the eleven pages read without a click, each with no console error, no CSP report, no broken image, no sideways scroll and no NaN, undefined or stuck Loading |
| #100 | Batch ten, on the owner's choices of 2026-11-27: #99's register row; the 5G-NIDD models' notes with the pre-registered re-run's figures (the Models panel's and, republished README-only on the owner's approval, the Hub cards': qsh-telecom-5g-nidd-gbm at 1dc49c4f0ff9 and qsh-telecom-5g-nidd-federated-ckks at ec821ec91448, each differing from its previous card only in its notes, the 62 pinned file digests unchanged); two counts the docs had let drift held to their sources (the threat model's twenty published models, crypto-agility's 25 algorithms) and README's Models row split as the page runs the models (eighteen with ONNX Runtime, two only from their weights files), its existing gate extended; the research files read again at their sources (marimo 0.26.0, SilentWood v3, iDASH 2026's winners, the SBSeg 2026 benchmark's figures read on its PDF, Abraheem and Edhirig's zero-shot 5G-NIDD-to-NetsLab test, ePrint 2026/3021 named and not adopted); the telecom verdict no longer calling for a change it records as made; checklist QC28 in the gate. Local gate green on 330490e (21:59 to 22:37) and on the final head bba3b79 (23:35 to 00:13); CI green on both runs; merged as 1717eea (its tree that of the green head), deployed the same day (box on `main` at 1717eea, bundle `index-D4ppy7HS.js`, the security headers and the walkthrough's origin checked by the script); walked in the owner's Chrome, cache-busted, no console error: the telecom page's Models panel showing both 5G-NIDD models' new notes (the re-run's figures, the federation's limit sentence) and the re-run's card, with no sideways scroll; and the eleven pages read without a click, each with no console error, broken image, sideways scroll, NaN, undefined or stuck Loading |
| #101 | Batch eleven, on the owner's choices of 2026-11-27 and 2026-11-28: the walkthrough on marimo 0.26.0; ML-DSA-65 against NIST ACVP's keyGen (10 cases) and external, pure sigVer (15) and Project Wycheproof's ML-DSA-65 classes (29 cases) and X25519 low-order points (31 refused, 5 valid), each subset verbatim with its upstream SHA-256 after every upstream case passed, held by three new negative controls, and the Validations page's ML-DSA card; the hybrid KEM's RFC 10024 aborts (section 4.2's ciphertext length, section 4.3's all-zero X25519 secret, every transcript width) in both languages, the ML-KEM-1024 combiner vector regenerated at its own widths, nothing claiming an RFC 10024 group; a secure-aggregation round refusing a dropped, repeated or unknown client's share, naming it; the federated 5G-NIDD sample's per-row record (republished at 3fc4f358ed70); #100's register row; three checks that passed without checking (the node-check run list, the re-run's hand-copied figures, the CSP walk's Lattigo buttons); and the CSP walk itself, which the batch's a7bb60f had broken (a one-backslash word boundary in a template string reached the page as a backspace, so the first gate, 45/45 on 86e9da3, pressed no action anywhere) and which had looked on the last tab only: fixed in a79e390 (actions on every tab, each use case's required buttons, labels logged, the Validations page's buttons by their labels). Local gate green on a79e390 (02:32 to 03:10; the walk pressing medical 8, genomics 1, telecom 2, satellite 2, DeFi 1 actions, the published re-score run on the linked graphs, 17 of 17); CI green; merged as 99fdfcf (its tree that of the green head), deployed the same day (box on `main` at 99fdfcf, bundle `index-OL0IGLFe.js`, the security headers and the walkthrough's origin checked by the script); walked in the owner's Chrome, cache-busted, no console error: the Validations page's ML-DSA card at 25/25 (keyGen 10/10, sigVer 15/15, ACVP-Server 975de31) beside ML-KEM's 10/10; a telecom run re-scoring its four published models, the federated 5G-NIDD one row by row (2,048 of 2,048 decisions as recorded, largest margin difference $`4.04 \times 10^{-5}`$); a finance run through all nine stages, its federated stage through the new refusal (four clients, six rounds) and its five re-scores PASS; the walkthrough on marimo 0.26.0 on its own origin, cross-origin isolated, its notebook run (105 of 113 columns identical); no CSP report on any of them |
| #102 | Batch twelve, on the owner's choices of 2026-11-27 and 2026-11-28: #101's register row; the tabular square module at any number of classes (finance's two unchanged); the telecom square network pre-registered, trained on seeds 5 to 9 and adopted with every criterion met (test FLamby metric 0.9905 to 0.9919 against the linear student's 0.9632), in place of the linear student on the page's encrypted 5G-NIDD path under B, the owner's choice after the full suite found a run under A2 above the page's $`10^{-3}`$ rule (30 runs a set: A2 $`3.0 \times 10^{-4}`$ to $`1.07 \times 10^{-3}`$, once above; B $`9.1 \times 10^{-6}`$ to $`2.5 \times 10^{-5}`$, never), stated in a dated addendum; every page's encrypted models declared once, and finance's texts that still named the replaced linear student corrected; four checks against outside data pre-registered and frozen before any figure, then run (BUS-BRA: the BreastMNIST models at AUC 0.59 to 0.66 against 0.79 to 0.92; SatQKD: Eq. (2) reproduced on every row, the pre-registered comparison counting the zenith loss twice and a post-hoc one, labelled so, within a few percent on the counts; RED-LIQ: the 20 percent fee read at the block, the page's rule overstating every ratio; PFCP: the establishment day not recognised); the party ledger and Results (JSON) checked on the medical and DeFi pages, and every card with a download classified; the CNN student under MPC recorded on all 156 test images (16.2 s median); every local graph held to its pin after two stale fp32 copies were replaced; gate 45/45 on 970a70d after a first gate's four failures were fixed; CI green; merged as 122e6e2 (its tree that of the green head), deployed the same day (box on `main` at 122e6e2, bundle `index-BHu7FGs7.js`, the security headers and the walkthrough's origin checked by the script); walked in the owner's Chrome, cache-busted, no console error: a telecom run with the 5G-NIDD square network under B on 2,048 flows (largest logit error $`1.26 \times 10^{-5}`$, no decision changed, accuracy 0.9917, criterion 3 holding); a finance run whose Benchmark card, fit note, SHAP footer and canvas lane name the square network, nineteen PASS; the use-case cards; the home page's diagram; a medical run with the hospitals' ledger; a DeFi run whose garbled-circuit messages carry their measured size (4,723,095 B); no CSP report on any of them. After the merge the five approved Hub cards were republished README-only, each the approved draft with every other file unchanged, and their pins moved with this row |
| #103 | Batch thirteen, on the owner's choices of 2026-11-28: #102's register row and the five README-only Hub republishes' pins; three checks against outside data on their pages, each card reading a file written from its record (BUS-BRA on the medical page; SatQuMA's key lengths on the satellite page; a PFCP detector on unseen attack days on the telecom page); the lending rule taking Aave V3's protocol fee and naming e-mode, with all 28 same-asset RED-LIQ-2026 events of 2026 on Aave's rule once each event's fee is known; the use-case cards naming every model their page encrypts; SatQuMA's single-photon error cap as a named option of both finite-key bounds, off by default so the page keeps the papers' bound, and a second SatQKD addendum, written after the results and saying so, whose Check B'' brings this project's key to 1.01 to 1.08 of SatQuMA's with the cap, the satellite's statistics and SatQuMA's one-second slots, the card saying SatQuMA caps and the page does not; the BreastMNIST models on a second site (BrEaST-Lesions-USG, AUC 0.49 to 0.63), framed on the lesion and adapted without labels, none lifting them; a PFCP label audit finding the labels fixed by their endpoints and three runs' labels at odds with their attack's message, the card warning on those days; a first gate failing two decision-curve records still naming the pre-republish revisions, fixed with the Hub's listing (only README.md differs) and re-gated, every blocking gate passing on b13e8dd; CI green; merged as a680479 (its tree that of the green head), deployed (box on `main` at a6804794, bundle `index-B2myk6Py.js`, the security headers and the walkthrough's origin checked by the script); walked in the owner's Chrome, cache-busted: the satellite card's statement and second table, the telecom card's warning and its three doubtful days, the medical card, the use-case cards, and a DeFi run whose 34 liquidations each split into the liquidator's part and the protocol's 10 percent of the bonus; no console error and no CSP report |
| #104 | Batch fourteen, on the owner's choices of 2026-11-29: #103's register row; BrEaST-Lesions-USG's AUC for every BreastMNIST model on the medical page's BUS-BRA card, with its interval and TCIA's data citation; the two students retrained on BUSI's lesion crops (BUSI fetched with the owner's Kaggle token; pre-registered, CPU, five seeds), all three criteria holding for both (BUS-BRA crops 0.739 and 0.754 against the published students' 0.545 and 0.556; BrEaST crops 0.648 and 0.690 against 0.570 and 0.627; CKKS within the page's rule) and falling to 0.599 and 0.563 on whole frames, so the page keeps its students and the card gains one line; a BUSI data card; the two crop models staged privately on the Hub with every file verified by hash, kept private on the owner's choice because BUSI's authors publish no licence; PFCP detection on 5G-Attacks (its labels the attack tool's IP options; SAGE-5GC's split scoring 0.919 and 0.832 here against its 0.966 and 0.996, and 0.899 and 0.721 without the IP fields, 0.900 and 0.723 after batch 15's AUC tie correction) and on CTD5G (labels re-derived from its markers by a standard-library pcap reader; floods found on message structure alone at a 0.3 to 0.9 percent false-positive rate); every blocking gate passing on c099a9f; CI green; merged as 774fea2 (its tree that of the green head), deployed (box on `main` at 774fea29, bundle `index-CjNHgmr0.js`, the security headers and the walkthrough's origin checked by the script); the medical card walked in the owner's Chrome, cache-busted, with no console error and no CSP report |
| #105 | Batch fifteen, on the owner's choices of 2026-11-29: #104's register row; SAGE-5GC's own code and data on 5G-Attacks, pre-registered, in an isolated environment at its commit 7920128 (HBOS 0.976, IForest 0.961 and kNN 0.706 against its Table 3's 0.989, 0.952 and 0.717 with RobustScaler, kNN's precision, recall and F1 to the digit; with the IP fields dropped after its imputation 0.978, 0.922 and 0.706, before it 0.955, 0.803 and 0.694, so its random-forest imputer carried IP information; its parameters chosen with attack labels); why CTD5G's floods separate, pre-registered (every attacker request carries an IE sequence and a length no benign message of its type carries) with a post-hoc addendum frozen before its counts (no attacker request carries the PFCP MP flag every benign request carries, so message type and flags alone find every request); the AUC tie correction, post hoc (the five PFCP checks' shared helper counted ties against the positive; midranks, scores widened to float64; the five re-run with every other figure identical, the held-out day byte for byte, the moves listed; the leak screen too, its 22 of 46 features unchanged), the PFCP card naming the re-run records with its figures unchanged; every blocking gate passing on e25e044; CI green; merged as cde8b16 (its tree that of the green head), deployed (box on `main` at cde8b169, bundle `index-CjNHgmr0.js`, the security headers and the walkthrough's origin checked by the script); the bundle unchanged since #104, the release changing data files and documents only; the telecom card walked in the owner's Chrome, cache-busted, naming the re-run records with every figure unchanged and no CSP report; before the deploy, the twelve pages read without clicking found nothing broken, `/api/*` answered 404, and the QCNN under CKKS matched the circuit in the clear on finance, medical and telecom, the satellite tree under CKKS on all 529 rows (largest difference $`4.04 \times 10^{-8}`$, no decision changed), and the DeFi re-score 0.0803 within $`10^{-9}`$ of its record |
| #106 | Batch sixteen, on the owner's choices of 2026-11-29: #105's register row; a telecom card for the three audited 5G-core PFCP datasets (`PfcpDatasetsAuditCard`, reading `web/public/data/telecom/pfcp_datasets_audit.json`, which the outside-data exporter writes from the committed records: 5G-Attacks labelled by the attack tool's 28-byte IP header, SAGE-5GC's own code reproducing its table with its imputer carrying the IP fields, CTD5G's attacker requests lacking the MP flag every benign request carries; each dataset credited with its download, citation and licence, figures only); every HE parameter set the code reads held to the Homomorphic Encryption Standard v1.1 (23 places, 9 distinct sets, all within the 128-bit post-quantum column for a ternary secret, the $`N = 8192`$ square-network set at exactly 202 bits, each square network's three rescalings covered, the code's sets equal to the CBOM's); the 45 arXiv papers cited from 2026-08 on re-read on arXiv and ten statements corrected where they were written (Trimming, arXiv:2608.00375, withdrawn by its author on 2026-09-09); the outside-data cards' files at six decimals, which fixed three shown figures double rounding had moved; the 34 pre-registrations indexed in REFERENCES.md; every blocking gate passing on a8e3345; CI green; merged as 59a3883 (its tree that of the green head), deployed (box on `main` at 59a38833, bundle `index-BfGBDwqv.js`, the security headers and the walkthrough's origin checked by the script); walked in the owner's Chrome, cache-busted: the telecom card's rows and credits as its records, the BUS-BRA card's bound 0.420 and the SatQKD card's 0.142 and 0.067 with none of the old figures left on either page, no CSP report and no horizontal overflow; every use case run end to end (finance 12 of 12 stages with five re-scores passing, the square network under CKKS on 8,192 rows, the run signed with ML-DSA-65 and verified, and the QCNN under CKKS giving class 0 as in the clear; medical 9 of 9 with five re-scores, CKKS agreement on 171 of 171 rows and the QCNN under CKKS as in the clear; genomics 8 of 8 with CKKS agreement on 30 of 30; telecom 8 of 8 with four re-scores, the QKD student under CKKS on 600 of 600 rows with its garbled-circuit argmax matching, the 5G-NIDD square network under B on 2,048 flows with no mismatch, the federation's last round replayed bit for bit on 333 of 333 coordinates and the QCNN under CKKS giving intercept_resend as in the clear; satellite 6 of 6 with four re-scores and CKKS agreement on 529 of 529 rows; DeFi 6 of 6 with the QCNN re-score 0.0803 over 4,096 borrows within $`10^{-9}`$ of its record); the five other pages read without a broken image, an overflow or a CSP report, no console error anywhere, and `/api/*` answering 404 |
| #107 | Batch seventeen, on the owner's choices of 2026-11-29: four square networks against their pages' models, each pre-registered and run as frozen, none changing a page (WDBC: fewer held-out errors, a median of 7 against 11, but a lower AUC, 0.9961 against 0.9988; the QKD-layer student: macro-F1 0.9856 against the linear student's 0.9883, so the one-row path is not extended; the satellite forecaster, on the GPU: the teacher's 23 of 29 anomalies in every seed but a mean forecast MAE of 0.2918 beyond the ridge's 0.2761 plus 0.01; the 5G-NIDD federation, on the GPU: 0.9893, within 0.005 of pooling, but below the first station alone, 0.9899; every network within the CKKS fidelity rule in 30 runs a set with fresh keys, the satellite stretch in 3.0 and 4.6 s against the page's ridge path's 22.1 s, the federation's last round replayed bit for bit by the page's own code, 2,569 of 2,569 coordinates); a test that recomputes every verdict from the records; the 5G-Attacks check's window ranks recorded as ranges (623 of 780 pairs tie); #106's register row; every blocking gate passing on 033b1bf; CI green; merged as 0ddf755 (its tree that of the green head), deployed (box on `main` at 0ddf7555, bundle `index-BfGBDwqv.js` unchanged, the release changing data files, documents and scripts only, the security headers and the walkthrough's origin checked by the script); read live in the owner's Chrome, cache-busted: the footer v0.86.0, no CSP report and no console error on the home and satellite pages |
| #108 | Batch eighteen, on the owner's choices of 2026-11-29: a third research sweep, works since 2026-08 not cited before, each read at its arXiv or ePrint record; the QKD key called a finite key by its named formula, not a composable one, on every page, in README and the docs, after a review published on 2026-09-08 (Tupkary et al., Rev. Mod. Phys. 98, 035003, Sections 6.1.1 and 6.1.2: Lim et al. 2014's phase-error estimate is an approximation rather than a true bound, and Rusca et al. 2018 inherit that and need the key rounds' error count), the computed keys unchanged; the finance ceiling at TCEE's Table 2 row (77.88, ACM ICAIF '26, its 64/19/17 split and Chronos-2 embeddings stated) on the owner's choice, and the six finance Hub cards republished README-only after a dry-run diff showed the ceiling line alone changing (README.md the only file differing at the old and new revisions; the pins and the two decision-curve records moved with that evidence); Microsoft SEAL 4.7.3 (a BGV-only fix) and liboqs GHSA-4v62-6gqr-8xw7 (SLH-DSA, unreachable here) recorded; the satellite square network's validation fit beside the ridge's; #107's register row; version 0.86.1 in the package, the web package and the CBOM; every blocking gate passing on ba89650 (a first run on 9c85e84 failed one checklist test, a new row's prefix outside the legend, fixed outside the tree); CI green; merged as 3c63431 (its tree that of the green head), deployed (box on `main` at 3c634314, bundle `index-BZBUeZrX.js`, the security headers and the walkthrough's origin checked by the script); read live in the owner's Chrome: the footer v0.86.1 on all twelve routes, no page's HTML containing 'composable', the telecom fibre chart's new legend, the finance Models rows at ceiling 0.7788, no CSP report and no console error; tagged v0.86.1 (annotated, on 3c63431) and released as 0.86.1 on the owner's approval |
| #109 | Batch nineteen, on the owner's choices of 2026-11-29 and 2026-11-30: the medical client encoder with an encrypted square head, pre-registered twice and each run as frozen; the first (a label-free autoencoder's 64-value latent) missed criterion 1 (a mean of 0.8326 against a threshold of 0.8875) and met the rest, the same head on the teacher's features reaching 0.9005; BreastMNIST's near-duplicates (52 of the 156 test images at a Pearson r of 0.98 or more to a training or validation image; without them the teacher 0.9146 to 0.9134 and the page's student 0.8198 to 0.8219); the second, judged on the 104 test images without a near-duplicate with the paired DeLong test under Holm's step-down in criterion 1, passed by R1b (a 4.7 MB client CNN distilled from the teacher's features on CC BY 4.0 unlabelled ultrasound pools, 0.9091 against the control's 0.8393 and the teacher's 0.9134) and R1a, and not by the label-free R2 and R3; R1b published on the Hub (staged privately, every file equal to its local SHA-256, made public on the owner's approval) and on the medical page's new card, which calls the encoder teacher-guided; the nine HE parameter sets inside Bossuat et al. 2025's Table 5.2 (the tightest by 12 bits); Haener et al. on /value and the post-quantum aggregation and PSI literature in the threat model; curve25519-dalek 5.1.0 for RUSTSEC-2026-0620 in both Cargo lockfiles; #108's register row; every blocking gate passing on bf24bc3 (OSV-Scanner's offline databases refreshed first: the earlier run on 2fea8f3 had passed on a week-old copy that predated the advisory); CI green; merged as 7e67ee4 (its tree that of the green head), deployed (box on `main` at 7e67ee43, bundle `index-Dbyo_jo_.js`), read live in the owner's Chrome: the medical page's encoder card on all six choices (A2 and B, on 8, 104 and 156 images: the largest decryption error $`7.4 \times 10^{-7}`$ to $`1.6 \times 10^{-6}`$ under A2 and $`1.3 \times 10^{-8}`$ to $`8.1 \times 10^{-8}`$ under B, every decision unchanged, AUC 0.9171 on the 104 and 0.9229 on all 156, the record's); /value naming Haener et al. (secp256k1 in about 26 days on 19,397 trapped-ion qubits, 63% success); every use case's run (finance 12 of 12 stages and five re-scores PASS; medical 9 of 9 and six, the encoder's on 156 rows among them; genomics 8 of 8, CKKS on 30 of 30 rows; telecom 8 of 8 and four; satellite 6 of 6 and four; DeFi 6 of 6, the QCNN re-score 0.0803 within $`10^{-9}`$ of the record); the QCNN under CKKS on finance, medical and telecom (classes 0, 0 and intercept_resend, as in the clear, the largest readout differences $`3.3 \times 10^{-10}`$, $`2.2 \times 10^{-10}`$ and $`8.7 \times 10^{-10}`$); no FAIL, NaN or CSP report on any route, the footer v0.86.1 on the five overview routes and the not-found page; /api/health, /api/run and /api/models 404 |
| #110 | Batch twenty, on the owner's choices of 2026-11-30: #109's register row; a fourth research pass, the 24 arXiv works of 2026-08 to 2026-11 the tracked check records did not name (all 24 among the second pass's 45) read again at arXiv, all existing, none withdrawn, none with the wrong authors, and nine sentences that had said more than or other than their paper corrected where they stand (FlowShield's BybitML names no licence; the CKKS reaction attack's ternary key; the distillation study's finding about unknown traffic, by an addendum to the frozen 5G-NIDD student pre-registration rather than an edit; the bit-flip studies' C-CKKS; the QKD control-plane findings' symbolic adversary; Q-TRACE's one platform; FESC's boundary; Maczan's venue; SPOQC's tests), and the 2026 DOIs each read; eight prose spans of mathematics in five GitHub-rendered documents put in the house form; the model-choice comparison re-checked for the teacher-guided client encoder against the published split designs; every blocking gate passing on c966563 (OSV-Scanner's offline databases refreshed first); CI green (12 of 12); merged as 21b17c2 on the owner's approval (its tree that of the green head) and deployed, documents only, the bundle unchanged |
| #111 | Batch twenty-one, on the owner's choices of 2026-11-30: #110's register row; the teacher-guided client encoder (R1b) on two sites it was not trained on, pre-registered and frozen before any image was scored: on BUS-BRA's 532 unseen patients (935 images) AUC 0.633 against the control's 0.578, a one-sided paired DeLong p of 0.0024 under Holm, so E1 holds; on BrEaST-Lesions-USG, a site it never saw, 0.514 against 0.629, so E1 does not hold there, the teacher near chance too; under CKKS within the page's rule ($`3.0 \times 10^{-6}`$ under A2, $`8.2 \times 10^{-8}`$ under B, no decision changed); both sites stated on the medical page's card, in the registry note and on the Hub card (republished README-only after the merge); the CBOM's metadata (the `pre-build` lifecycle, `SECURITY.md` as its security contact, the organisation, Apache-2.0, a package URL without a version, the generator) and the OIDs RFC 8103 and RFC 7693 assign, scored against CISA's 2026 minimum elements by cdx-validate 13.9.0 in CI's `sbom` job and the gate's step 11o (10 of the 14 automatable controls pass; the four that fail are pinned with their reasons); cdxgen's report job on 13.9.0; every blocking gate passing on 6a4b55a (OSV-Scanner's offline databases refreshed first); CI green (12 of 12); merged as c5cf957 on the owner's approval (its tree that of the green head) and deployed (the bundle `index-Yfbpsrzb.js`) |

Findings worth keeping from those:

- **A sample's rounding is a defect in the benchmark, not in the model.** OPS-SAT's sample reproduced 0.9509 against the card's 0.9660: six-decimal features flipped 8 of 529 segments. Its graph was exact
  (0.9681, 0.9189, 0.9660). Samples are now written at float32 precision, and the sample reproduces the card.
- **The student's CKKS in the page's thread blocked it.** 138 long tasks and 21.8 s of a 24.5 s run; in a Web Worker 4 tasks and 0.57 s locally, 3 tasks and 381 ms on the deployed site. The CKKS itself is about 21 s either way.
- **The medical page's curve was for the majority class.** On BreastMNIST, class 1 is "normal, benign", 73% of the rows. The malignant curve reads ResNet-18 30 of 42 (0.714), ResNet-50 13 of 42 (0.310), student 24 of 42.

**The audit of 2026-11-08.** Every distinct line of the project's private plans, orders and running notes was read against `main` in eight passes. A sample of 15 findings across the passes was re-checked by hand and all held. Most of
what the passes found was a claim that outlived its code, in the project's most common form: a fix that reached one place. This entry records what it changed and decided.

- **The decoy reference values are resolved.** Ma et al.'s Figure 2, read on the rendered page, starts near $`2.5\times10^{-3}`$ per pulse at 0 km, and its caption gives 142.05 km. At $`q = 1/2`$ this model gives $`2.56\times10^{-3}`$ and 142.19 km, and at $`q = 1`$ it would start at $`5.1\times10^{-3}`$. So the curve is at the $`q`$ the paper names and the model is right there. $`R/\eta \approx 0.11`$
  is the paper's low-loss closed form above its Eq. (12), which carries no $`q`$ (0.1124 at its $`\mu = 0.48`$). $`R/\eta^2 \approx 0.15`$ has no published counterpart and is this model's own output. `tests/test_decoy_reference.py` says which is which and computes the closed form.
- **Quantum kernels, a GP classifier on a quantum kernel, and QELM / QRC are declined for finance and medical.** Pre-registered (criteria hashed before any run, 2026-10-30), five seeds, on the QCNN experiment's own rows and an exact state vector. Worth adding only if a method beats the shipped QCNN by a supported margin and also beats a classical RBF-SVM given the same hyperparameter search.
  All 14 quantum pairs fail the second test. The closest, an IQP projected kernel on finance, is $`+0.010`$ against the RBF-SVM, 95% interval $`[-0.008, +0.036]`$.

  | method | finance minority F1 | medical accuracy |
  |---|---|---|
  | shipped QCNN | $`0.787 \pm 0.072`$ | $`0.893 \pm 0.015`$ |
  | logistic regression | $`0.860 \pm 0.015`$ | $`0.953 \pm 0.027`$ |
  | RBF-SVM, classical control | $`0.905 \pm 0.025`$ | $`0.953 \pm 0.022`$ |
  | QSVC, fidelity kernel | $`0.892 \pm 0.016`$ | $`0.951 \pm 0.025`$ |
  | GP on a quantum kernel | $`0.889 \pm 0.020`$ | $`0.949 \pm 0.024`$ |
  | QELM / QRC | $`0.890 \pm 0.028`$ | $`0.935 \pm 0.018`$ |

  The gain over the QCNN comes from using a kernel machine, and a classical one gets the same gain: on this encoding the fidelity kernel is exactly $`\prod_j \cos^2((\theta_j - \theta'_j)/2)`$, and at the bandwidths validation chose it aligns 0.985 and 0.992 with the RBF kernel. *Reopens if* one of them beats a tuned RBF-SVM under pre-registered criteria on fresh seeds.
- **A citation corrected.** arXiv:2501.10083 is one author's reworking of Sutradhar and Om, Sci. Rep. 11, 2206 (2021), which the code and the references now cite. CC BY 4.0 permits the reworking with credit, so the bundled PDF stays, and `DATA_LICENSES.md` section 8 records both licences.
- **One recorded exception to the dependency rule** (bincode 2.0.1 through Polytune) and **the NVIDIA licences read for the published timings**: both in `docs/development.md`.
- **The ML-KEM in IKEv2 status re-read at the datatracker on 2026-11-08**: still draft-09, IESG state RFC Ed Queue, RFC Editor state Awaiting First editor, no number assigned.
- **Small defects fixed**: the full deployment's band message names its count; the protocol read-out and the QKD fields say so under PQC-only; the generic graph node names the operation that runs; `/value` carries the simulated-channel banner; the medical page says federated averaging is not by itself a privacy guarantee; the per-pulse fractions are named `_per_pulse`; `QKDParams.basis_prob` reads config; two student notes follow their generator.
- **New gates**: the IDS signature tables in Python and TypeScript agree (`tests/test_r86_ids_signature_tables_agree.py`); every merged pull request has a line above (`tests/test_every_merged_pr_is_in_the_record.py`); the poster's parameters and cited files stay put until the notice (`tests/test_poster_freeze_until_the_notice.py`).

Left for the owner, each named where it is decided: republishing the two student cards (the note changed locally); which of the planned-and-not-built items (3-to-5-party PSI, Quantum RF, the VAE filter, WebM export, a stage on hpmpc) to build, which the owner asked to have judged against the code and the literature rather than declined.

### Round 86, 2026-11-08: the medical CNN under MPC (the owner's request of 2026-11-07)

**The ask.** The student's ReLU, pooling and argmax ran in the clear in the client after each layer was decrypted, which the page said and the owner asked to change. Decided by the owner: a separate module, so the poster's `web/src/lib/clientFHE.ts` is untouched, and larger masks than the frozen path's 16 bits.

**The design, and what the primary sources changed in it.** Gazelle's shape (USENIX Security 2018), read in full with Delphi, CrypTFlow2, Cheetah, Flash, BLB, EncFormer and FESC. Four corrections came from that reading:

- The published CKKS hybrids mask over the plaintext ring. Bounded real masks hide a value only statistically, and BLB's theorem does not cover them, so the run reports its own bound.
- Masks encoded from real values leave every slot's imaginary part unmasked, so the server adds the ciphertext's conjugate first. This needs a conjugation key, which the frozen path's key set does not have.
- A ReLU's output returns to CKKS as a real, so its re-masking has to be over the integers and not modulo $`2^l`$.
- Exact ReLU is kept. Flash's $`x^2 + x`$ needs exact BFV arithmetic: over CKKS reals a $`2^{30}`$ mask squared decodes with an error of about 700.

**Results** are in [`models-and-benchmarks.md`](models-and-benchmarks.md#the-cnn-student-under-mpc): the same class as the clear network on 156 of 156 test images, 17.1 s median, 69,167 AND gates. No weight changed, so nothing retrained. An early setting of $`2^{30}`$ on the first dense layer gave a bound of $`2^{-18.6}`$, because a dense layer's other slots hold partial sums and they are masked too; $`2^{36}`$ gives $`2^{-22.5}`$ to $`2^{-24.2}`$ at no cost in the class.

**A ReLU costs 86 AND gates, not 230.** Garble's `+` is three ANDs per bit; the circuit writes its adders bit by bit. Compiling 800 ReLUs at once took 75 s and 4 GB natively, and a batch of 56 takes under a second and is compiled once.

**Checks.** `web/scripts/check_hybrid_cnn.mjs` runs a held-out image through the real node-seal and Polytune, in CI and in `scripts/ci_local.sh`, and asserts the class against the clear network, the size of the circuits, the bound, the client's view being masked, and the weight-holding class having no decryptor. Seen to fail with the mask left off, with the server keeping its share, and with the conjugation uncounted. The crate's own tests hold the circuit to the plaintext ReLU over the integers. `tests/test_r86_cnn_student_note.py` holds the student's note to its generator.

**Left for the owner.** The Hub's copy of the student's note and card still describes the layer-by-layer path alone, until the owner approves a republish. (Settled since: on 2026-11-12 every pinned card on the Hub, this student's included, equals what the registry generates, and every local file the pins record matches its digest.)


### Round 86, 2026-11-08: the remaining fact-checks, read at source, and the last open rows

Twenty-three claims or papers the audit of 2026-11-08 marked unverified were read at their origin. What changed the repository:

| claim | what the source says | change |
|---|---|---|
| The roadmap's "Reference implementations (2026, commercial-OK)" | Three of the repositories have no licence file (GitHub API, 2026-11-08), so nothing grants the right to copy them, and five were last committed in 2021 or 2024 | Heading, intro and five rows now give each licence and last commit, and mark the three as read-only |
| "Classical tensor-network simulation matching annealing results" | King et al. (*Science* 388, 199) claim beyond-classical simulation; Tindall et al. (*Science* 392, 868) match or beat the annealer on the lattices they ran; D-Wave's comment (arXiv:2504.06283) disputes the rest | The sentence names all three and the dispute |
| HEPRS "4.9 s and 3.3 GB" | The introduction gives that; the results section gives about 10 s and 3 GB on one machine at ring dimension $`2^{13}`$ | Both are given |
| TFHE-rs "citing missing WASM threading and the 2 GB ceiling" | Zama's page gives no reason for omitting FHE computation; 2 GB is its own figure, and WebAssembly's limit for a 32-bit memory is 4 GiB | The record and `docs/use-cases.md` say so |
| DL04 at 5.7% (Wu et al., *Quantum Engineering* 1, e26) | The abstract gives no number and the full text needs a subscription, in the browser too | Both statements are marked unconfirmed |
| Three finite-key papers "supersede" Rusca et al. | Only Mannalath et al. (PRL 135, 020803) is tighter statistics of this kind, by more than 22% analytically and 38% numerically at 30 dB | The record says which and why |
| `clientQFL.ts`: arXiv:2607.28191 "implements exactly this scheme" | It builds Bell et al.'s SecAgg+ with self-masks over a sparse graph, and injected no dropouts | The comment says so; the entry is in `references/REFERENCES.md` |
| "No commercial-OK real QKD-attack capture exists" and "methodology-grounded" | arXiv:2508.12749 reports anomalies recorded on an experimental receiver with no stated data release, and the signature values are this project's own | "No public real capture was found"; the corpus is named for what it is, in the registry, the bundled files and the telecom cards |
| NIST IR 8547 rows as "requirement" | The final report (2026-10-27) says "NIST will deprecate", and "deprecated" still means usable at the data owner's risk | A new firmness, `announced`, on the two rows |
| "ML-KEM-768 + PPK (RFC 9370, 8784)" | IANA's IKEv2 entry cites the Internet-Draft, in the RFC Editor queue on 2026-11-08 | The network diagram reads "ML-KEM-768 (draft)" |
| BSI's TR-02102 page "updated 2026-10-02" | The page shows no update date; it now names RFC 10024 | "read 2026-11-08", and RFC 10024 named |

Twelve further sources entered `references/REFERENCES.md`, each with what was and was not read: the two CKKS fault-injection preprints (with a new residual-risk bullet in `docs/threat-model.md` naming `encrypted_agreement`, not the offline `crypto_fidelity`), Ferreira's PQC+QKD AKE, Barral et al., Harth-Kitzerow et al. (abstract only), Gillani et al., Rajabi and Toorani, Gholizade et al., ISO/IEC 5259 (metadata only), TRIPOD+AI, the joint ANSSI, BSI, NLNCSA and Swedish position paper, and Mazzone et al. Not adopted: arXiv:2506.09205 is not a QCNN result, `draft-zhao-nmop-network-management-agent` is an individual submission that does not say what the plan assumed, and AMLNet is no substitute (the CC BY record is deprecated by its author, and the corrected one is CC BY-NC).

**Agreement needs its floor.** `finance_aml.student` agrees with its teacher on 0.9829 of the 1,523,504 window rows. The teacher flags 759 of them (`docs/measurements/finance-test-window-tail-2026-11-06.json`), so a student that never flags would agree 0.9995. The record now carries both flag counts (759 and 26,151), and the card prints that reference beside the agreement. The calibration table prints the Brier skill against the base rate, $`1 - \mathrm{BS}/\mathrm{UNC}`$: +0.0652 for the teacher and -0.0124 for the student. The decision curve's caption says where the model is below zero and what that means.

**Rows and ledger items closed**, held by `tests/test_r86_open_rows_closed.py` and `tests/test_r86_finance_student_reference.py` (each seeded): the README flowcharts no longer call the comparison circuit a QCNN; the satellite summary says simulated; the visible first sentence of the genomics baseline carries the covariates and the 162 of 187 SNPs; the metric `qsdc_secrecy_capacity` is now `qsdc_eq8_bound`, because a negative value is the bound's expression and not a capacity; a scaled run's canvas leads with what was measured, and `mpc_nonlinear_measured_ms` and `mpc_comm_measured_kb` sit beside the scaled figures; the page's data line prints each bundled sample's credit and where its licence link and changes are; `night_tx` states that it assumes step 0 is midnight; and the SHAP bar for `cross_border` reads `transfer_or_cash_out`, since PaySim records no geography. Fan-in and fan-out are described as approximated by per-account aggregates, and the 5G-NIDD counterfactual as a shortcut of the kind Engelen et al. found rather than the same result.

**Reviewed and kept.** The phrase "the last 30 percent of the transactions in time order" appears 12 times on the finance page after a run. Each instance describes a different model's sample or an event-log line, and it is part of `eval_split`, which the Hub samples carry, so shortening it would change published files for no gain in accuracy. The repeated blocks the fact-check found on the telecom and medical pages are gone: a sentence-level scan of each page after a run finds only short repeats (a model's citation on two cards, one caption pair).

The text of four Hub repositories changed locally and has not been republished: `models/finance_aml_gbm/README.md`, `models/telecom_nidd/README.md`, and `models/telecom_qml_ids/{README.md,eval_sample.json}` (the sample's provenance sentence). (Settled since: on 2026-11-12 each of them equals its pinned copy on the Hub, the gbm's after its republishes of 2026-11-11 and 12.)

### Round 86, 2026-11-08: planned items the audit found unbuilt, settled

The owner's rule: confirm what exists, build what is recommendable as a research result, and leave out only what is impossible or of no value.

| item | what existed | decision | why |
|---|---|---|---|
| WebM export of a run | GIF and PNG only | **Built**: `FrameRecorder.encodeWebM`, offered where `MediaRecorder` can write WebM | The same frames, a file of about 0.5 MB, one dependency fewer than any muxer |
| 3-to-5-party PSI | Two-party OPRF only; a keyed-hash multi-party PSI was removed in Round 84 because both banks held the key | **Built**: one garbled circuit, three to five banks, in a Web Worker | No bank learns more than the accounts all of them hold, on the protocol the page already ships. Scope is eight accounts each: the original target of 10,000 accounts in 1 s is not met, and a quantum multi-party PSI is not attempted |
| hpmpc on the GPU | Built and measured on 2026-11-06 (matrix multiplication and convolution) | **Closed by the measurement** | hpmpc's GPU code covers those two; its non-linear layers stay on the CPU, so a GPU-accelerated non-linear half is not available from it, and `docs/findings.md` says so |
| Quantum random forest | Never built | **Declined, with a reopening condition** | The telecom corpus is separable by construction, so no classifier comparison on it can tell anything; on 5G-NIDD the gradient-boosted model is already at 0.98. The pre-registered experiment (this register, quantum kernels) found no quantum kernel beating a tuned RBF-SVM, and Gillani et al. (arXiv:2608.18155, 2026) find tuned forests matching or beating every hybrid they test on aggregate metrics, with one exception at the 1% false-positive point on NSL-KDD, where a four-qubit hybrid's gain survives false-discovery but not Holm correction (corrected 2026-11-29 on its text). Srikumar et al. (arXiv:2210.02355) compare the forest with QSVMs, not with a tuned classical forest. Reopen on a real QKD-layer corpus, or if a pre-registered run on 5G-NIDD beats the tuned forest on fresh seeds |
| VAE filter | Never built | **Declined, with a reopening condition** | On separable synthetic telemetry a filter has nothing to remove. The nearest work, Rasyidi et al. (arXiv:2512.05069), is withdrawn pending further experiments. A reconstruction-error score for traffic outside the training corpus remains a separate lead, and it needs a real novel-attack hold-out, which this project does not have. Reopen when one exists |

**The PSI's checks.** `cargo test` in the crate covers the circuit against the plain intersection, its size against the design, and the inputs it refuses. `npm run check:multi-psi` runs the module the page imports, in CI and in `scripts/ci_local.sh`: seeded with the zero-filter removed it fails four checks, and with the shuffle removed it fails one. In a browser tab three banks took 2.6 s, four 7.4 s and five 15.4 s, each matching the clear intersection.

**WebM.** A run's recording decoded as `video/webm`, 486,076 bytes, duration 3.56 s, in Chromium.

### Round 86, 2026-11-08: the bills of materials, the weak gates and the type scale

**CBOM and SBOMs.** See `docs/development.md`, "Bills of materials". The CBOM lists the 21 algorithms this code calls (23 since PR #37 added threshold CKKS and threshold BGV on Lattigo, 24 since PR #43 added the DeFi page's 2-of-3 committee), four of which a large quantum computer breaks (X25519, ECDH P-256, the OPRF over ristretto255, and WRK17b through its oblivious transfers). `tests/test_r86_cbom.py` holds the document to the generator, the vendored schema, each entry's evidence in the source, and every cryptographic import. The test run on the first draft already found nothing missing, because `blake2s` and `chacha20poly1305` were added to the inventory after reading the imports rather than from memory; the import scan is what keeps that true. Nothing here is a claim of conformance.

**Weak gates, each seeded and seen to fail.** `qkd_params=None`; a block size spelled `40_000 * 1`; a bold clause wrapped across lines; a card whose Gap section differs from its record; `DATA_LICENSES.md` in the deadline scan; document basenames unique (the reachability gate accepts one). Declined: pinning the QKD band's crossing points, which the finite-key block model moved and the chart computes on each render.

**The type scale** (the owner's choice recorded earlier and not carried out): body line height 1.5, card headings at body size, HTML notes, badges and tables at 12 px or more. Chart axes and the use-case canvas keep their sizes, because they are fitted to fixed geometry; `check_text_overlap.mjs` passes in both fonts.

### Round 86, 2026-11-09: the DeFi lending page

The owner's idea, an Alice-Bob dynamic lending simulator with quantum-safe elements, built in the order the owner approved: the model, the private check, the page, the verification.

**The correction to the approved design.** The design memo kept prices and thresholds public and hid only Bob's balances. Written down as code, that protects nothing: Bob can compute his own margin, so the mask and the circuit have nothing to hide from anyone, and the result is the same as Bob stating the bit. The thresholds are therefore the pool's own here, which gives the mask and the circuit a job, and the page says plainly that with public thresholds the check protects nothing. The flow did not change; what each side hides did. The owner is told at the merge.

**Found by running it, each now held by a check.** A debt of `-1e-18` after a full repayment made the utilisation negative, and the first swept paths threw in the browser: `check:lending` now sweeps 420 paths. `onDone?.(++done, ...)` skips its arguments when there is no callback, so the worker pool never finished: `check:lending-private` now drives the pool through a stub `Worker`, and that check was seen to fail on the defect. A fully closed position has a margin of exactly zero and a sign set by noise: a closed position is no longer checked.

**Read at source (2026-11-09).** Aave's `LiquidationLogic.sol` makes the close factor 100% at or below 0.95, where the memo had said below, and the model now does the same. Its licence's change date has passed for `aave-v3-core` and falls on 2027-03-06 at the latest for `aave-v3-origin`, so the page no longer gives the licence as the reason nothing is copied. Aave V4's target health factor is not modelled, and the page says so. `references/REFERENCES.md` lists what was read and how far.

**Client resources.** The sweep and the checks run in up to four Web Workers (half the logical cores at most), each with its own SEAL and Polytune wasm, and the page reports how many cores' worth of work the pool did. SEAL's wasm build has one thread and has no GPU path, so WebGPU has nothing to do on this page, and the card says so.

### Round 86, 2026-11-09: who holds the lending check's key

The owner asked for the two arrangements to be judged on real 2026 use and on the literature, read at origin, before choosing; `references/defi-lending-key-custody.md` is that reading. Liquidations do not wait for the borrower, and the systems being built keep the key in a threshold network, so a separate key holder is now the default, and the bilateral arrangement stays as a mode.

**What changed.** Bob sends one ciphertext. The pool applies each public settlement to it as a plaintext update, so it follows his position without him. Only masked margins reach Carol, over a second hybrid session, and she signs the bit. Her key crosses to each worker because every party is in this tab, and the page says so.

**Checks, each seen to fail on its seeded defect.** `check:lending-private` runs both arrangements on the real SEAL and Polytune: not applying a settlement fails it, as does a signature that does not bind the bit, and as does a message from Bob during a check. A seed with two partial liquidations of Bob is in the run.

### Round 86, 2026-11-09: what `IdleTime` was, and what the ceiling was

Found while choosing two columns to draw for audit item B18. `IdleTime` holds 17 values, all multiples of 128, one for each attack session and base station, so it names the file. From Round 50 the published 5G-NIDD model read it and scored accuracy 0.9829.

Without it the model scored 0.7616, and no model reading those columns could pass 0.7685. That was first read as a shortage of information per flow, and the first explanation of the column as the capture time was ruled out by the dataset paper's capture dates. Looking at the addresses behind the two classes that confused then showed the cause: the published file holds one attacker's UDP flood twice, the same 281,529 flows labelled Benign in the first base station's file and UDPFlood in the second's. The two captures hold the 421,471 packets behind them with identical timestamps, and $`1 - 281529/1215890 = 0.76846`$ is the ceiling. The account is in `references/5g-nidd-metric-profile.md`.

The loader removes the Benign copy and asserts the count. On the 934,361 rows left, accuracy is 0.9979 and macro F1 0.9972, and training on one base station and testing on the other gives 0.9973 and 0.9877, against 0.4199 and 0.6059 on the rows as published. Those are recorded on every run in `contradictory_copies`. The owner chose this over keeping the rows as published, and chose to take the window features from the raw captures forward separately as research.

**Checks.** `tests/test_r86_nidd_contradictory_copies.py` covers the rule, the published sample, the record and the real file, and was seen to fail on each of six seeded defects. `tests/test_r86_no_file_label_feature.py` reads every published tabular sample for a column whose every value is a Unix time. The loader's traps 3 and 5 fail if either property of the file changes. The trainer refuses accuracy outside 0.99 to 0.9995, which is where the copies or a file label would put it.

### Round 86, 2026-11-09: window statistics from the captures

The owner asked for this after the first reading of the 5G-NIDD ceiling, and kept it as research when that reading was withdrawn. `scripts/research/nidd_window_features.py` reads the captures with no third-party parser, writes one causal row per conversation per second over windows of 1 and 10 seconds, and tests one base station against the other. Without TTL, UDPScan reaches F1 0.99 across base stations where the flow model without TTL reaches 0.05. SYNFlood's weakness is TTL itself: about a third of the first station's SYN flood arrives with TTL 64 and all of the second's with 63. Windows are no replacement, since SYNScan falls to 0.33 in one direction on 34 windows. The demo keeps the flow model. The numbers and the reasoning are in `references/5g-nidd-window-features.md`.

The owner also asked whether a walkthrough belongs on the demo. A marimo export ran under the demo's headers; the assessment is `references/notebook-walkthroughs.md`, and nothing is deployed.

**Checks.** `tests/test_r86_nidd_window_features.py` builds a capture byte by byte and reads it back, shows that no row changes when later packets are removed, and holds the write-up to the record. It was seen to fail on six seeded defects, and a first version of the causality test that passed on a future leak was replaced.

### Round 86, 2026-11-09: a walkthrough a reader can re-run

The owner chose one marimo notebook, with Pyodide served from the demo itself. A marimo export loads Pyodide from a third-party CDN by default, which would have added an origin to a page whose claim is that its code comes from this site. The build fetches every file against a recorded sha256 and points marimo at the copies. The notebook reads 200 pairs of the flows 5G-NIDD holds twice and shows that 105 of the 113 columns agree in every pair, and which 8 do not. See `references/notebook-walkthroughs.md`.

**Checks.** `tests/test_r86_walkthrough.py` reads the record, the Dockerfile and the excerpt, and applies five defects to copies of the record, each refused. CI runs `--check` and the notebook under CPython. The page was run with every third-party host name in the export replaced by an invalid one. The routing was read under the demo's Caddyfile, and the stage was built.

### Round 86, 2026-11-09: what the satellite does when two-way QSDC cannot close

The owner asked whether the page's "QSDC NOT AVAILABLE" line was the specified result, and what current practice would do instead. It was: an independent recomputation gives $`e = 0.011083`$, $`g = 532.66`$ and an Eq. 8 bound of $`-80.818`$, as the page printed. Eq. 8 closes at this error floor only up to $`g \approx 7.7`$ dB, against 27.26 dB on this link. The reading at source is in `references/REFERENCES.md`, "One-way quasi-QSDC". The verdict stays. The owner chose to send the telemetry as well, by the one-way protocol that has since been demonstrated past where two-way stops, with a modelled key pool and the plot.

**What runs now.** `src/qsh/qkd/stike.py` and its twin `web/src/lib/stike.ts` model STIKE (Pan et al. 2025): the rates of their Eqs. 3 and 4 from the QKD stage's own decoy estimator, the reservation of a key as long as the spread codeword, the return of the key of pulses Bob did not retain, the regeneration at the Eq. 3 rate, and the three ways it can refuse. The stage runs it only when two-way QSDC has not delivered, and the log and the canvas say which of the two happened. A run that sent the telemetry one way no longer also says it fell back. `telemetry_delivered` keeps its meaning, delivery by two-way QSDC, so nothing that reads it changes. Two controls set the pool and the spreading. The default is 128 Mbit against the 98.5 Mbit one frame reserves.

**The plot** on the satellite page's Downlink tab draws the two-way bound and Eqs. 3 and 4 per pulse against the loss from transmitter to detector output, on the page's own link, with this link's loss marked and four published measurements for scale. Their loss is each paper's channel, receiver optics and detector, stated in the source, and their rate is the measured rate over the 1.25 GHz clock. They are fibre, and 1.4 km of air plus 10 km of fibre.

**Result on the default link.** Secrecy $`3.36 \times 10^{-5}`$ bit per signal pulse, QBER 1.12%; the 74-byte frame takes 98.5 million signal pulses, 1.97 s at 100 MHz, reserves 98.5 Mbit and spends about 11.8 kbit, and 3.3 kbit is regenerated. Two-way stays positive only up to 15.5 dB on the same axis, against this link's 35.2 dB.

**What it does not claim.** It is quasi-QSDC: it rests on a key both ends already hold, assumed provisioned before the pass. The rate is asymptotic, as Pan et al. derive it, and they leave the finite-length analysis open. Spreading with a majority stands in for their LDPC code, so it spends more key per message bit. It is not a satellite result: no source read reports QSDC or quasi-QSDC over a satellite link. `docs/threat-model.md` has the section.

**Checks.** `tests/test_r86_stike.py` reproduces Sun et al.'s gains and places Eq. 3 inside their measured key rates, recomputes every plotted point from the Python estimator, checks the two-way closure against its closed form, and re-derives the four published points from the papers' own terms. `tests/test_r84_integrator_wiring.py` runs the browser's stage in node for both outcomes. Each check was proved on a seeded defect, including the one that first came back silent: a charge of every pulse to the pool in TypeScript passed until the test bounded the spend by the retained count.

### Round 86, 2026-11-09: the audit's remaining items

The audit of the planning records left these open. Each is settled here, or by the owner's choice of 2026-11-09.

- **Model cards.** A card could print the right number under the wrong metric's name, because the gate asked only that the artifact records the number. `tests/test_a_model_card_states_what_its_weights_state.py` now holds a row naming macro F1, minority F1 or accuracy to a key for that metric. Proved on a real card with two metrics swapped.
- **The QCNN's tree.** Both cards say "a tree of two-qubit blocks, classically simulable in linear time". The check behind it lived outside the repository. `tests/test_r86_qcnn_tree_is_a_tree.py` evaluates each tree artifact from one-wire states alone, $`n - 1`$ merges, and matches the full state vector to $`10^{-5}`$; shuffled angles do not match, and a seeded coupling across pairs fails it.
- **Polytune upstream.** `scripts/audit_deps.sh polytune` runs daily and fails on a change to issue 63 or 100, or on protocol source past the pin. Read on 2026-11-09: 12 commits past the pin, none of them protocol source.
- **liboqs.** The development machine now builds 0.16.0 from the tag and with the flags the Docker image uses, and the version warning is gone.
- **The GPU tier** has a hash-pinned lock, `requirements-gpu.lock`, written by `scripts/lock_requirements.sh`.
- **The QOT figure's reopening condition** watched a file Round 80 replaced. It now names the use-case canvas, by the owner's choice.
- **`/orchestration?usecase=`** is kept and documented in `docs/use-cases.md`.
- **Plain-text formulas.** 32 more moved to the house math form. Quotations are left byte-exact.
- **The demo container's log** had no size limit. `docker/docker-compose.demo.yml` now rotates it at 10 MB, three files.
- **The satellite diagram's lane** said only "QSDC NOT AVAILABLE" on a run that sent the telemetry one way. Its second part now says so.

### Round 86, 2026-11-09: what the browser runs is what was published

A pin names a commit and says nothing about what a server returns for it. `scripts/pin_hub_hashes.py` now hashes the bytes of every file the browser fetches at each pin, 35 files across 11 models, compares each Git LFS file with the digest the Hub states, and writes `models/hub_file_hashes.json`. The registry exports them per model, and `web/src/lib/pinnedFetch.ts` checks each ONNX graph, weights file and evaluation sample before anything reads it. A file that does not match, or has no entry, is refused: the run says which file and which digests, and no other figure is put in its place. The published-model log line gives the digest it matched.

**Checks.** `tests/test_r86_hub_file_hashes.py`: the record is for the revision each model is pinned to, so a republish fails it until the script is run; every file the browser fetches has a digest; every Hub fetch goes through the check before it is read; the check refuses altered bytes and a missing entry. Eleven seeded defects, each caught. On a local build with `fetch` replaced to flip one byte of each ONNX file, the finance page reported `the file served hashes to e867b6118655a50e..., not the 54511ef70652acb0... recorded for this revision, so it was not used`, for both models it fetches, and ran neither.

**What it does not cover.** The in-browser LLM's weight shards, which the WebLLM engine fetches itself; its integrity option covers the configuration, tokenizer and model library. The record is as trustworthy as the site that serves it.

### Round 86, 2026-11-09: the trained QCNN with its input under CKKS

The page said the QCNN ran unencrypted, which it did, and which was the design since Round 25, when the old "QCNN (QHE)" path was found to be a coin flip. The owner asked what the private form could be. Every quantum route needs quantum resources a browser lacks: Broadbent and Jeffery (2015) and Dulek, Schaffner and Speelman (2016) need a quantum gadget per T gate, and the one server-held-QCNN private inference found, Ortega and Martin-Delgado (arXiv:2602.12712), is a simulation on five samples with two ancilla qubits per T gate.

The circuit here is simulated classically, as it already was, so the private form is a classical HE problem. Every shipped circuit encodes a feature on its own wire as $`\mathrm{RY}(\theta)|0\rangle`$, so the readout is exactly a linear form in the $`3^n`$ products of sines and cosines of the encoded angles: $`\langle O\rangle = \sum_P c_P\phi_P(x)`$ with $`c_P = 2^{-n}\operatorname{Tr}(AP)`$ (Schuld, arXiv:2101.11020). The client encrypts the products and the server takes one inner product per readout, one multiplicative level at the frozen parameters, power-of-two rotation keys only.

**Result.** `npm run check:qcnn-ckks`, in Node, on the module the page runs: the form differs from the circuit by at most $`8 \times 10^{-15}`$ on 200 rows of each artifact, the decrypted readout by at most $`2 \times 10^{-9}`$, and the class equals the clear circuit's on all 16 rows of each case. Medical (8 qubits, 6,561 terms, 2 ciphertexts) 0.15 s; telecom (7 features, 8 readouts) 0.5 s. The accuracy is the plaintext QCNN's.

**Compared with classical models, on the circuit's own split.** `scripts/train/qcnn_classical_surrogate.py` refits logistic regression on the same inputs (reproducing the recorded figure, which is how it knows it has the trainer's split) and on the same $`3^n`$ products. Medical accuracy 0.9535 for the QCNN against 0.9535 and 0.9419; finance minority-class F1 0.2286 against 0.4390 and 0.4889; telecom macro F1 0.9444 against 0.9764 and 0.9723. The QCNN has no teacher, since it is trained on labels, so these are its comparators, as Schreiber et al. (PRL 131, 100803, 2023) and Bowles et al. (arXiv:2403.07059) advise, and none of them shows a quantum advantage.

**The circuit on the page.** `recordQcnn` runs the simulator's own circuit function against a recording backend, and `QcnnCircuitCard` draws what it records, as blocks and then one block gate by gate. The check replays the recorded gates on a state vector and requires the circuit's readout, so the diagram cannot show gates the simulator does not apply.

**What it does not claim.** It is not quantum homomorphic encryption. The evaluator knows the circuit, and the scores determine the form's $`3^n`$ coefficients. Both parties are in one tab. No claim of priority is made: searches for homomorphic evaluation of a simulated QNN found nothing, with Semantic Scholar and DBLP rate-limited and ePrint blocked.

**Checks.** `tests/test_r86_qcnn_under_ckks.py`: the Python form is the circuit's readout and equals the browser's to rounding; the class under TenSEAL is the clear one; the selector offers it only with a trained circuit; both QCNN sites go through one function; the panel states what it is not; the surrogate is on the circuit's own features. Six seeded defects fire: a sign in the features, a dropped rotation step, a gate lost by the recorder, a sign in the Python readout, the selector option, the CI step.

**The CBOM** now lists the Hub-file digest check and this CKKS path among the code's uses of SHA-256 and CKKS.

### Round 86, 2026-11-09: one published finance MLP, on features that can be compared with the literature

Audit item B19 found the full deployment still pricing MLPs with random weights on finance. Trained tiers on the teacher's 32 per-account features replaced them, and on the owner's questions the tiers were examined against the literature: the 32 features reach F1 about 0.2, the level of the "basic features" row of the Graph Feature Preprocessor paper (Blanusa et al., ICAIF 2024, Table 5: 19.75 for XGBoost on HI-Small), so they could not be compared with the published 56 to 68. The page's model-size selector had been removed in Round 20 because it invited comparisons of shapes nothing had trained, so this is one model and one switch.

`scripts/train/finance_aml_fan.py` adds 79 per-transaction features, computed in the open: fan-in and fan-out, the spread of amounts and the time since each account's last edge in windows of one hour to three days, and scatter-gather counts, in batches of 2,048 as that paper processes them (its library is proprietary). Strictly causal windows, with nothing from the current batch, reach F1 0.196 on the booster; these reach 0.401. No label is read. The data was checked before training: no non-finite value, no constant column, and no single feature above AUROC 0.752 on the test window.

**Result, over the whole held-out window** (1,523,504 rows, 2,321 laundering), with scaling and seed chosen on validation: the MLP $`[111, 128, 64, 2]`$, 22,722 parameters, F1 0.3350, AUPRC 0.3059; the median over its five seeds 0.3696 and the range 0.335 to 0.405. XGBoost on the same inputs F1 0.4006, AUPRC 0.3358. On the page, 192 ReLUs in garbled circuits, 42.7 MB and about 5 s, and the class and logits match the clear network. It does not reproduce the published figures: it has no cycle enumeration or message passing, and its split is 56/14/30.

**What the model is not.** The registry's `finance_aml.gnn`, "Multi-PNA+EU transaction GNN", is a different thing: a card for an architecture this project has never trained, with no Hub repository, kept for its published target of 68.16.

**Licence.** The model's `weights.json` carries 16 held-out rows for checks, which are Data under CDLA-Sharing-1.0, so the file states the licence, link, credit and changes, and a test now holds every weights file that carries rows to that.

**Checks.** `tests/test_r86_trained_tiers.py`, `tests/test_r86_mpc_mlp_wiring.py` and `npm run check:hybrid-mlp`, the module the page runs against the trainer's logits, in both CI paths. The Hub repository was republished with the owner's approval at `3bddcf0` with its pin and digests recorded.

**The local gate.** An interrupted `scripts/ci_local.sh` left its preview server on the scan's port, and the next run's text-layout gate read the old build. The script now refuses a busy port, checks that the page it scans is the build it just made, removes the server on any exit, and limits the scan's time; `tests/test_r86_ci_local_preview_guard.py` holds that.


### Round 86, 2026-11-10: a figure beside each model

The owner asked that the pages explain their models the way a reviewer expects, starting with the transaction-network figure of the AML literature. Each figure reads data the page already ships or the run's own result, in the clear, and says so.

- **Finance.** `scripts/data/build_transaction_graphs.py` writes `web/public/data/finance/transaction_graphs.json`: six laundering-labelled components of the AMLworld test window, chosen by a fixed rule and named for the pattern their edges form (fan-out, fan-in, gather-scatter, bipartite, cycle, chain), and up to 30 edges around each of the 16 rows the published MLP can score. Account identifiers are replaced by letters per figure, and the file carries the CDLA-Sharing-1.0 notices. `HI-Small_Patterns.txt` is not used: the shapes come from the labelled edges.
- **Medical.** Occlusion sensitivity (Zeiler and Fergus, Sec. 4.2) of the CNN student on the image it has just run under MPC, patches of 6 by 6 at stride 2, computed in the clear. It explains the model, not the protocol, and the caption says so.
- **Genomics.** A locus plot of the 183 variants of PGS000072, from the published scoring file, with the credit, link and change note its CC BY 4.0 licence asks for.
- **Telecom.** The confusion matrix of the student on its 600 held-out rows, recomputed in the page from the shipped weights; 593 of 600 correct, equal to the recorded 0.988333.

`tests/test_r86_model_explanations.py` holds the shipped data to its sources and the drawing code to its captions, including that the confusion matrix reproduces the recorded accuracy. The text-layout gate covers the new figures at both widths and in both fonts.
### Round 86, 2026-11-10: what closed disclosures had hidden from the layout scan

A walk of the deployed pages at 1280 px with every `<details>` opened, each SVG label's box compared with the others and with its container, found the finance transaction graphs' edge numbers overprinted at hubs, the genomics locus plot's names overlapping and one past the plot, the telecom confusion matrix's counts at 1.08:1 contrast, the circuit card's top and longest labels clipped by a pixel, and corner ticks meeting on the private-against-plaintext scatter and two lending charts. `web/scripts/check_text_overlap.mjs` had never opened a disclosure, so the first four had never been measured. It now opens every one before it scrolls and measures; run on a build from before the fixes it fails on the locus plot and the confusion matrix, and on the fixed build it passes in both fonts. The deployed read after the fix is clean at 1280 px and in a 375 px frame (`docs/verification-log.md`).

**HF2, a standing condition (moved here from the private checklist, 2026-11-13).** Every repository under the
`Daemons-Q` Hugging Face account is referenced by a registry entry's `hf_repo`, and every `hf_repo` exists on the Hub;
an orphan is either registered or deleted by the owner. Checked on 2026-11-13 against the Hub's public API: 14
repositories on the Hub, the same 14 in the registry, no datasets.

### The public history rewritten a third time (2026-12-01): the BUSI-crop weights

**Why.** The two BUSI-crop students' `weights.json` files (batch 14; trained on BUSI, whose authors publish no licence;
staged on the Hub, private, by the owner's choice of 2026-11-29) were tracked in this public repository by an error
from 2026-11-29 until 2026-12-01. On 2026-12-01 the owner chose to take them out of the tree and out of the whole
history.

**The rewrite (the owner's choices of 2026-12-01).** git filter-repo removed both paths from every commit. It strips
commit signatures, and GitHub signs the merges it makes, so every commit from the merge of pull request #1 (2026-11-07)
on has a new id: 853 of the 1,604 commits on `main`, whose 110 GitHub signatures are gone. Each rewritten commit keeps
its author, committer and dates, and its message but for the commit ids it cites (34 messages, which now cite the new
ids); its tree is the old tree minus the two files, and no other file changed in any commit. The tag `v0.85.0` is
unchanged; `v0.86.0` and `v0.86.1` point to the rewritten commits. The public repository was renamed
`QSMPC-QKD-QHE-AI-Hybrid-archive-20261202` and made private, and a new public repository took the original name, so
the old ids left public view. Pushed to it: `main` and the three tags, with Actions off for that push, so that no run
tested a tree whose tests still expected the weights; the releases 0.85.0, 0.86.0 and 0.86.1 were re-created from
their saved notes, with no asset. Pull-request numbers restart at 1 (the table below). The old branches stay in the
archive, and the rewrite's commit map is kept outside the repository.

**What follows.** The weights are kept under `private/`, the one folder `.gitignore` names, on the machine that
exported them, and on the Hub, private; each folder in `models/` keeps its card, manifest, export report and a
`model_summary.json` without the trained parameters. In the same pull request every commit id this repository cites
from 2026-11-07 on was rewritten to the new id through the map, on the owner's choice: 283 citations in 49 files, data
files included (the training commits in `models/metrics.json` and in the page's configuration, so the bundle changes);
six digit runs inside numbers in two evaluation samples are values, not ids, and stay. Two frozen pre-registrations cite
a commit: the finance QCNN's (`references/finance-qcnn-amlworld-preregistration.md`), whose SHA-256 therefore moved
from `5a411b05...` (frozen and run on 2026-11-26) to `d7fc978f...` in the script that checks it, its record (which keeps
the first) and the house-style test; and the 3D nodule student's addendum, which nothing pins. The rewrite changed
nothing else in either text. Copies made outside GitHub before the rewrite are out of reach.

**Closed without a merge (2026-12-01, the owner's choices).** Dependabot opened #2 (torch 2.11.0 to 2.13.0 in
`spaces/qsh-inference`, GHSA-rrmf-rvhw-rf47, low, in `torch.jit.script`): closed, and the alert dismissed as a tolerable
risk, since the Space pins torch inside ZeroGPU's supported range (2.8.0 to 2.11.0), its `app.py` calls no torch function,
and the Space is not deployed. The zod alert (GHSA-mrhx-c7xc-m3w5, in `prototypes/net-bench` only) was dismissed on the
same grounds as `osv-scanner.toml`'s exception, which accepts it until 2027-02-23. #2 merged nothing, so the table below
has no row for it (the register's test reads merges).

**What merged since the third rewrite** (pull-request numbers restart at 1 again; each line is the merge's own
description).

| PR | What it did |
|---|---|
| #1 | The first pull request after the third history rewrite (the owner's choices of 2026-12-01): the BUSI-crop students' weights written under `private/`, the one folder `.gitignore` names, with a `model_summary.json` beside each card and the HE parameter-set check reading only tracked weights (the 2026-12-01 record: 23 places, 9 sets); the browser verification checklist, the reference PDFs without a grant and the full 1000 Genomes matrices kept under `private/` too, the gate, the tests, the loader and the scripts reading them there; react-router 7.18.7 (GHSA-2rq8-3rm6-2w8f and GHSA-qhgm-jj2j-75wj, unreachable here); batch twenty-two (the MCP channel verifying with the sender's own algorithm, the CBOM attested on every push to `main`, sbomqs 2.1.4, the fifth and sixth research passes, the ETSI deadline executed, a documentation audit of about forty statements); every commit id cited from 2026-11-07 on rewritten to the new history (283 citations in 49 files; the finance QCNN pre-registration's pin moved; the two BUSI manifests re-staged privately; the two digest-naming cards re-exported); #111's row and the third rewrite in the register; every blocking gate passing on d6dba75a (OSV-Scanner's offline databases refreshed first; the secrets check run with the deploy values); CI green (every job; the first CBOM attestation on `main`); merged as 4bb30a7c on the owner's approval (its tree that of the green head) and deployed |
| #3 | Batch twenty-three (the owner's choices of 2026-12-02 and 2026-12-03): the documents checked against the code and the records (61 findings, nine duplicated passages reduced to one, the maths in the house form, `DATA_LICENSES.md` section 8 adjudicating the four reference PDFs kept outside and one licence corrected, the private checklist's row IDs kept out of the public documents by a test); the seventh and eighth research passes (cryptography 51.0.0 with OpenSSL 4.1.1, the filesystem MCP server 2.4.1, minimatch 11.0.10, the walkthrough's Pyodide lock scanned package by package with pymdown-extensions 11.0.2, ITU-T Y.3840, CROSS's new home, Nikitin and Gursoy's published paper, four lines of `DATA_LICENSES.md`); the AI Act's Art. 111(4) transition read at its end (the register's blocker stamped, four files in the past tense, the pages reviewed 3 December 2026); finance's linear student titled "Linear student (replaced)" with a line naming what replaced it, and the layout scan reading each page's own titles; the live walk that reads every result and the external-link check; the keyboard chart that threw; route counts with no visitor data; the free `actions/cbom-check`; the medical encoder card's Hub pin on its README-only republish; every blocking gate passing on fdfd01cf; CI green; merged as c323a6b1 on the owner's approval (its tree that of the green head) and deployed (the bundle `index-C7F11BRW.js`) |
| #4 | Batch twenty-four (the owner's choices of 2026-12-02 and 2026-12-03): C2PA 2.5 manifests signed with ML-DSA-65 in the tab (the COSE layer held byte for byte to RFC 9964 Appendix A.2, the certificates to RFC 9881 Appendix C, the store in a PNG, a JPEG, at the end of a text and beside any file, 21 RFC cases the page runs), its classical twin read by c2patool 0.29.0 in CI (the Ed25519 twin valid and untrusted, the ML-DSA store's hashed URIs and data hash matched and its claim signature unsupported by the SDK, a text file unsupported), and the signer certificate's authority key identifier the SDK asks for; the CBOM read under the PKI Consortium's example policy for NIST IR 8547 (all 159 findings of the group's own evaluator matched), ML-DSA-44 in the CBOM (26 assets) and sbom-tools' reading re-recorded; the regulatory clock's UK, Canada, Japan and G7 lanes, the EU's NIS2 proposal and NSA's advisory, and the clock as an Atom feed and a JSON Feed dedicated to CC0, each entry dated by the day its row last changed; four figures from published tables (OPS-SAT-AD's thirty detectors, MedMNIST v2's BreastMNIST methods, two papers' HI-Small F1s, and each row's encrypted error against its plaintext margin); the walk reading the charts that show values only under the pointer; the research pass of 2026-12-03; every blocking gate passing on 50d8c271; CI green; merged as 46d12722 on the owner's approval (its tree that of the green head) and deployed (the bundle `index-CqJ_DdSn.js`) |
| #5 | Batch twenty-five (the owner's choices of 2026-12-03): Polytune moved to 0ceb86e7, past upstream's fix for GHSA-49vp-5r6p-c323 (unpublished on 2026-12-03: an output party accepted a missing output-wire share), with the threat model saying what it meant for a demo whose semi-honest parties share one tab; formulas typed as prose written in the house form (dimensions and one-letter equalities in eleven documents, scientific notation in 28 places of the register, products and equalities in eight more) and the house-style test finding scientific notation, products of numbers and one-letter equalities, nine frozen pre-registrations held at their hashes; the IKEv2 ML-KEM status line checked again on 2026-12-03; sbom-tools' reading re-taken on the changed CBOM; the AI Act analysis saying why the C2PA tool does not mark the Agentic AI download; the live walk waiting for the QCNN-under-CKKS class line; #4's register row; the ninth research pass; every blocking gate passing on 946315b7; CI green; merged as 24bf11d7 on the owner's approval (its tree that of the green head) and deployed (the bundle `index-CFZLXWrt.js`) |
| #6 | Batch twenty-six (the owner's choices of 2026-12-04): each use case's figures, comparators and cited numbers read again at their sources since 2026-08, page by page, every finding read again at its source before a change (the tenth research pass); finance: the date rule's minority-class F1 0.382 on the test window, Bilgi et al.'s 99.25% and 63.72 said as their paper says them, and the published ceiling moved to ExSTraQt's 78.90 under GFP's split (TCEE-PNA's 77.88 and MEGA's 75.81 kept as the previous ceilings); medical: NoduleMNIST3D's split as MedMNIST v2 states it, Baltruschat et al.'s table numbers, Gecko's 136 of BreastMNIST's 156 test images beside R1b's 135; genomics: Chen et al.'s East Asian AUROC 0.526 for PGS000783; telecom: Isha et al.'s classes sharing three attacks; satellite: the 2026 re-analysis of Khmelev et al.'s session as a third row of the Network tab's table, OpsSatNet named on the OPS-SAT-AD card, and ESA-ADB's 0.007 floor described as its DMLR version states it, set by hand; twelve Hub cards' README text changed, published again after batch 27 once every card was the registry's; #5's register row; every blocking gate passing on af3eeea7; CI green; merged as d6087cc1 on the owner's approval (its tree that of the green head) and deployed (the bundle `index-BDK3XImX.js`) |
| #7 | Batch twenty-seven (the owner's choices of 2026-12-04): the square networks' logits bounded under CKKS by `scripts/certify_square_logit_bound.py` (weak Lagrangian duality with stored multipliers, interval arithmetic for the 3D student; finance at most 6,215, the 2D BreastMNIST student 947, the 3D nodule student 6,941, all inside A2's 8,191.58; telecom's 5G-NIDD network not certified over its clip box, a corner attaining -639,591, and the encoder's head without a box), the wrap-arounds measured through the page's module, and the tabular module refusing before it encrypts any row past 99 percent of the set's headroom; the Agentic AI panel's fetches counted by UTC day and country by a collector that keeps no address, header, path or user agent (DB-IP Lite, CC BY 4.0), added to the deployment only where a private directory is named; every published card held to the registry's card (ten regenerated); the Models panel showing where a ceiling comes from; the live walk naming the page and step it stopped at, and the layout scan waiting five minutes for a run; Kern et al. cited beside the bound; #6's register row; every blocking gate passing on 30043bbf; CI green; merged as f03d1fdc on the owner's approval (its tree that of the green head) and deployed with the country counter (the bundle `index-DmL7dETj.js`) |
| #8 | Batch twenty-eight (the owner's choices of 2026-12-04): the twelve Hub pins moved to the cards published again after #7, README only, the Hub's file listing giving README.md as the only file changed (`models/metrics.json`, the file hashes, the page configuration and the six records that hold a revision, each record with a dated `hf_revision_moved` entry); Transformers.js 4.3.2 and WebLLM 0.2.89 (web-llm's split runtime packages installed and not shipped, its bundle carrying them inline; the notices gate requires both engines; the libraries this project builds serve 0.2.89 unchanged, upstream keeping `modelVersion` v0_2_87/base); marimo 0.26.1 for the walkthrough, its Pyodide kept at 314.0.0 because marimo's bundled loader refuses another core; the in-browser Python re-checked; #7's register row; every blocking gate passing on abb3a050; CI green; merged as 2d7ccb2a on the owner's approval (its tree that of the green head) and deployed (the bundle `index-Nc6wW3NP.js`) |
| #9 | Batch twenty-nine (the owner's choices of 2026-12-04, the deferred findings of the same review folded in on the owner's standing preference for few pull requests): a model the page no longer encrypts named as replaced in the Published model select, its block and the WebGPU table (`nameOnPage`); the walkthrough's Pyodide pin held to the loader marimo bundles; the live walk writing each page's text for a content review (`WALK_TEXT_DIR`), and the finance page read against its records, 33 findings: figures read from their records again, statements brought up to date, plain errors, pre-registration and process labels replaced by names or dates, one model under one name, the agreement caption on points that are differences of two encrypted scores, the browser's MPC named as the argmax (`mpc_part`), the corpus note's lift as the caption prints it, the six finance cards regenerated; an evaluation sample cut off at the network asked once more, and the walk failing on a published model that did not run or, after one retry, on a second chance trip of the QRNG stream's health tests; the link check giving each address two seconds; a report from the EU usage counter's day files; #8's register row; every blocking gate passing on 17256766 (the first runs caught the model-card check going inert, a test pinning the old lift and a chance trip of the stream); CI green; merged as ba9bb573 on the owner's approval (its tree that of the green head) and deployed (the bundle `index-C7a1Kd3n.js`) |
| #10 | Batch thirty (the owner's choices of 2026-12-04 and 2026-12-05): the medical page read against its records, 32 findings verified at their sources and 30 fixed here: the blurb and the privacy line naming every published model, the Swiss hospital's own score counted from the run, small magnitudes in scientific notation, models named by their titles with the key beside them, the ResNet-18 a reference beside MedMNIST v2, the chest X-ray card's published seed, the heart-sound card's sources below 0.5 listed arm by arm, the licence linked where the credit names it, and two model cards regenerated (the ResNet-18, the chest X-ray FedAvg); the other two (the BreastMNIST ResNets' sample provenance) left to the Hub, on the owner's approval, after the merge; #9's register row; every blocking gate passing on 13391487 (the run before it failed on two tests reading the old wording); CI green; merged as ca0da612 on the owner's approval (its tree that of the green head) and deployed (the bundle `index-WnD3QiHa.js`) |
| #11 | Batch thirty-one (the owner's choices of 2026-12-05): the DeFi, genomics, telecom and satellite pages read against their records, 102 findings verified at their sources and fixed here (DeFi 21, genomics 24, telecom 30, satellite 27): the DeFi run's ledger logging both handshakes with their parties, the health-factor readout reading each series at its own hour, the genomics reference curves read off each super-population's own percentiles, the privacy noise's second secure sum named, the telecom verification line printing 0.9976 as itself, the summary, privacy and data lines naming the published 5G-NIDD models, the satellite thresholds card stating its own design, a one-event stretch said for what it is, and eight model cards regenerated (four satellite, four telecom); the nine Hub pins the uploads after #10 moved (eight README-only republishes and the two BreastMNIST ResNets' samples with their provenance corrected), each record with an `hf_revision_moved` entry; the two site-file square networks named by their declared labels; filelock 4.3.3; the eleventh research pass; #10's register row; every blocking gate passing on bce1d44c (the run on 14ac1d45 failed on the reviews' own edits, fixed in 28007d72); CI green; merged as 819334ed on the owner's approval (its tree that of the green head) and deployed (the bundle `index-DBDxNaVy.js`) |
| #12 | Batch thirty-two (the owner's choices of 2026-12-05): the home, value, use-cases, validations and orchestration pages read against their records, 39 findings verified at their sources (one fixed in #11, 36 here, one kept with its reason, one fixed with the owner's approval): the run's ledger, figures and names, stale statements, and the CBOM's CKKS and WRK17b uses; the two telecom and three finance evaluation samples' texts and the finance student's card corrected on the Hub with the owner's approval, and the eleven pins those uploads moved, each record with an `hf_revision_moved` entry; the pre-gate's findings fixed (`clientFHE.ts` restored byte for byte for the FHE.org poster freeze, the clock legend's held phrase, text out of its nodes); #11's register row; every blocking gate passing on 7d835f97; CI green; merged as 39d2d78e on the owner's approval (its tree that of the green head) and deployed (the bundle `index-YtNvlyMI.js`) |
| #13 | Batch thirty-three (the owner's choices of 2026-12-05): the 21 published model cards and their evaluation samples read against the records, every finding verified at its source: 5 wrong facts or numbers, 22 stale or misleading statements and the low ones that held, fixed in the registry, the card builder and the sample generators (among them the CKKS student's sample counting 32 inputs of 114, the student's and the MLP's samples reading the teacher's AUPRC as their own, the 5G-NIDD sample's note on rows removed since, the BreastMNIST note against the 2026-11-30 duplicate count, LEAF's eight columns, the ResNets' shuffled rows, the encoder's one-seed figure beside the ceiling); all 21 READMEs republished and 16 samples re-uploaded with their texts corrected on the owner's approval, each read back from the Hub's listing, and the 21 pins moved with their records; #12's register row; every blocking gate passing on c0fd3eed (the run on 3d712b12 failed on three of the batch's own edits, fixed); CI green; merged as ddd48790 on the owner's approval (its tree that of the green head) and deployed (the bundle `index-C7gCOGdD.js`) |
| #14 | Batch thirty-four (the owner's choice of 2026-12-05): the notes inside four files the page fetches by their digests now say what each model is and what the page runs (the MLP's and the compact GNN's `weights.json` name the distillation towards IBM's Multi-PNA+EU probability, the booster's `feature_spec.json` the 11 causal per-account aggregates, the telecom student's `weights.json` and its page copy the garbled-circuit argmax since 2026-11-23), and the QML and telecom student cards' source line names this project's own synthetic data as generated here; six uploads on the owner's approval, each JSON compared with the Hub's copy before upload (the note alone differs) and each read back from the Hub's listing, and the five pins moved with the booster's decision-curve record; #13's register row; every blocking gate passing on b793e0e9; CI green; merged as 570d48c5 on the owner's approval (its tree that of the green head) and deployed (the bundle `index-CKF6zzSn.js`) |
| #15 | Batch thirty-five (the owner's choices of 2026-12-06): the regulatory clock's six new rows, each read at its source (Australia's ISM limits on ML-KEM-768 and ML-DSA-65, the ECCG's ACM v3, the Quantum Act proposal's Article 21 and MAS's three proposed dates) on two new lanes, with labels placed in tiers so that none overlaps, and the CBOM's note on the ISM beside IR 8547; the documents, the models record, findings, the threat model and the roadmap read against their records by four reviews, every finding checked at its source before anything changed; the licences read against what ships (the CycloneDX schemas' and the RFC code components' notices served at `/licenses/data-notices.txt`, the walkthrough's sources named, ESA-ADB's full credit on the satellite QCNN's page file); the twelfth research pass; a dated sentence in the AI Act analysis on when the Art. 50(1) disclosure arrived; #14's register row; every blocking gate passing on 9cb2fbf6 (a first run on 24183578 failed only because the clock rows' checklist ID repeated the feed's); CI green but for the node-seal audit, which every branch failed until batch 36 moved the lock; merged as 502ec6e8 on the owner's approval (its tree that of the green head) and deployed (the bundle `index-Dedn1jtp.js`) |
| #16 | Batch thirty-six (the owner's choices of 2026-12-06): node-seal 7.1.0 (Microsoft SEAL 4.7.3) in place of 7.0.0 (SEAL 4.1.2, behind upstream's 4.4.0 security update), `clientFHE.ts` unchanged byte for byte and the coefficient chains SEAL builds identical; review PI-14 made on node-seal's own build (`web/scripts/check_ckks_real_encoding.mjs` reads each plaintext's coefficients through SEAL's integer inverse NTT, not the decoder, and finds the page's masks, weights and inputs exactly antisymmetric); both builds' exception handling counted (exnref, so the CKKS paths need Chrome 137, Firefox 131 or Safari 18.4, as before) and the FHE.org poster's naming of 7.0.0 recorded in the freeze gate and the development guide; the first 32 finance inputs named for what they are (8 transaction attributes, 11 per-account aggregates computed causally, 13 structural features fitted on the training window) in two cards, three evaluation samples, the large MLP's feature spec, two page files and the documents, every generator writing the corrected text; the licence, link, credit and change note in seven published students' weights files (`registry.weights_file_licence`, every writer, a test holding the seven), each file otherwise byte-identical in its weights; the ESA QCNN's full credit and the satellite QCNNs' register rows; huggingface-hub 2.6.0; thirteen Hub files republished one at a time on the owner's approvals, each read back from the Hub's listing with that file alone changed, and every pin moved with it; #15's register row; every blocking gate passing on 9be3f12b; CI green; merged as 484df148 on the owner's approval (its tree that of the green head) and deployed (the bundle `index-DfCoPwpP.js`) |
| #17 | Batch thirty-seven (the owner's choices of 2026-12-06): C9, a pre-registered count of the 5G-NIDD test flows that repeat a training flow (`references/telecom-nidd-copies-preregistration.md`, frozen by SHA-256 in `scripts/train/telecom_nidd_copies.py` before anything was counted; one correction between the draft and the commit stated in the file), run as frozen: both models first reproduced their records, 95,824 of the 140,174 test flows (68.4 percent) have an exact copy among the fit flows, and on the 44,350 without one the square network's FLamby metric is 0.9330 (95 percent interval 0.9000 to 0.9581) against 0.9909 and the linear student's 0.8427 against 0.9632, so criterion 1 fails and criterion 2 holds and the model is unchanged; on the owner's approval the telecom caption adds one sentence read from `web/public/data/telecom_nidd/copies.json` (written by `scripts/export_telecom_nidd_copies.py` from the record, `--check` rebuilds it, credited and classed in the licence test); the Space README's first 32 finance inputs named as batch 36 named them elsewhere; the advisory lint's import-order finding; #16's register row; every blocking gate passing on f15e8fda; CI green; merged as 97de71a3 on the owner's approval (its tree that of the green head) and deployed (the bundle `index-it-kZhWb.js`) |
| #18 | Batch thirty-eight (the owner's choices of 2026-12-06): C9b and C9c, each pre-registered and frozen by SHA-256 before anything ran (`references/telecom-nidd-hub-copies-preregistration.md` 66552883; `references/telecom-nidd-dedup-resplit-preregistration.md` b69b4c1d), run as frozen: C9b, the Hub's two 5G-NIDD models scored without the test flows that repeat a fit flow - 64.4 percent of the gradient-boosted classifier's test flows repeat one and its macro-F1 falls from 0.9972 to 0.9812 on the rest, and the federated detector's 64.8 percent and 0.9295 against 0.9708, so both criteria fail and the models are unchanged; the registry notes and the page's Models section say so. C9c, removing the copies before the split and retraining keeps 335,848 of 934,361 rows, and on P2 of what remains the square recipe scores 0.9006 to 0.9578 over seeds 5 to 9 (mean 0.9312) against the linear control's 0.8709, so both criteria hold; the caption carries the sentence. recharts 3.11.3 in `web/`, with `CanvasMarks` reading the chart through its hooks rather than `<Customized>`, corner scatters in the Bland-Altman and satellite-residual charts (the build-by-build walk found both blank under recharts 3; `test_every_canvas_chart_gives_its_axes_data` fails on the old code), and the keyboard readout re-measured with the pin moved. #17's register row. Every blocking gate passing on c0684f75; CI green (20 pass, 2 skipped); merged as 4927191e on the owner's approval (its tree that of the green head). |
| #19 | Batch thirty-nine (the owner's choice of 2026-12-07): CS17, the provenance badge no longer says a WebGPU session ran on the GPU when ONNX Runtime placed part of it on its CPU provider. A WebGPU session is created at log severity 0 and `web/src/lib/ortPlacement.ts` reads ORT's own placement lines at creation, through one filter installed on the console and left in place (a per-create patch lost the second session's lines, because ORT keeps the function it first logged through); the badge has a third backend state, MEASURED (WebGPU, partly), which names the operators on the CPU provider, compute apart from shape, and a session ORT placed wholly on its CPU provider is reported as WASM. The fixture holds ORT 1.31.1's lines from the 2026-12-07 probe (the int8 ResNet-18 runs all 20 of its ConvInteger nodes on the WASM CPU provider, the Telemanom forecaster half of its nodes), and its test fails when the page's ORT pin moves. #18's register row. Every blocking gate passing on a0529e51; CI green (14 pass, 2 skipped); merged as aa5c7c3f on the owner's approval (its tree that of the green head). |
| #20 | Batch forty (the owner's choices of 2026-12-10): Polytune moved to cfd61f88, upstream `main` past sine-fdn/polytune#614 (no tag, no advisory), after the daily watch had failed since 2026-12-08 on `src/mpc/protocol.rs`. #614 turns two panics on bytes another party controls into errors: a garbled row that does not decrypt, and an input mask for a register that is not that party's input. The four points of the Round 68 review were read again at the new pin, upstream CI was green and the crate's tests passed; sine-fdn/polytune#615 (the pre-processing's inner length checks) is open and named in the threat model. The gradient-boosted and the federated 5G-NIDD models' Hub pins move to their README-only republish (67e67b5, 8a59ef0). CS17 gains a test of the page's own console path, which the per-create patch it replaced fails. #19's register row. Every blocking gate passing on 9b262b96; CI green (20 pass, 2 skipped); merged as 015608fd on the owner's approval (its tree that of the green head). |
| #21 | Batch forty-one (the owner's choices of 2026-12-10), each check pre-registered and frozen at its SHA-256 before anything was scored, and no page, model or card changed. `docs/qsdc-layers.md` sets out QSDC's seven layers (L0 to L6), the model behind each number, three rules and what is not claimed; the published-points check placed P4 at or below its bound, left P5 to P7 unplaced for an unstated input and P1 to P3 pending on a supplement. P1: a QBER monitor calibrated on honest IrelandQCI rows (Zenodo 21792844, CC BY 4.0) raised no significant false alarms under the attenuation transients, raised them under injected classical light at 7, 9 and 12 dBm with no added fibre and at every power with 50 km, and recalibration restored each under the pre-registered rule (narrowly at 9 dBm with no added fibre). #21's description said 7 and 9 dBm; the record says 7, 9 and 12. P2: with only its QBER input at six honest commercial levels, the shipped forest read 398 or 399 and its CKKS student 399 or 400 of 400 rows as normal, so the claim that it reads honest operation as an attack failed. P4: the three shipped 5G-NIDD models read all 600 benign TLS 1.3 flows (X25519, X25519MLKEM768, both key shares) as Benign, so that claim failed too; Argus 5.0.4 (GPL-3.0) stays in a local image that is never pushed. The CBOM-format check now checks the formats the schemas declare, with non-GPL checkers, and agrees with the specification on 90 of 90 examples. #20's register row; main merged in, not rebased onto. Every blocking gate passing on 3b2aac94; CI green (20 pass, 2 skipped); merged as 87e47395 on the owner's approval (its tree that of the green head). |
| #22 | Batch forty-two (the owner's choices of 2026-12-10): three QSDC models, each pre-registered and frozen at its SHA-256 before anything was computed, in Python and TypeScript twins, computation only. A (Zaunders et al. 2026, arXiv:2612.07575, CC BY 4.0, squeezed light): all seven checks pass; the iteration count derived from the stated capacity, 61,047, is 6.8% below the stated 65,519, recorded as a known difference, and nothing above 27.14 dB is shown. B (Zhang et al. 2022, Eq. 10, with the gain and the gap inferred): four of five pass; Table 2's 5.1 dB point lies outside its printed rounding, known before registration and kept as a failure; the capacity reaches zero at 18.38 dB. C (quantum-memory-free frames and a key pool on synthetic loss series): five of its six deciding checks pass, and a seventh only reports; the improving series starts at 18 dB, where the scheme never starts, so check 4 stays failing, and a post-hoc addendum decides nothing and is not on the page. The satellite page shows the three in one table without axes, its title and labels read from the frozen pre-registrations. Published points P1 to P3 placed at or below their bounds with the Pan supplement's inputs. The telecom honest-data card adds P1's narrow restoration: at 9 dBm with no added fibre the recalibrated monitor still alarms on 9 of 146 rows ($`p = 0.0055`$ against the held-out rate, above the per-test level of 0.0033). Version 0.86.2 and the CBOM regenerated. Polytune moved to 22b0a079, past sine-fdn/polytune#615 (length checks inside preprocessing), the Round 68 review redone there. #21's register row; main merged in, not rebased onto. Every blocking gate passing on 59839e54; CI green (20 pass, 2 skipped); merged as 21db731c on the owner's approval (its tree that of the green head). |
| #23 | Batch forty-three (the owner's choices of 2026-12-10): liboqs 0.17.0 (released 2026-12-09) in the image and on the development machine, closing the two verifier advisories accepted on 2026-12-01 (GHSA-454p-339c-wp9p in CROSS, GHSA-4v62-6gqr-8xw7 in SLH-DSA; nothing here registers either algorithm), with liboqs-python 0.16.0.2 unchanged and Classic McEliece now off by default (31 KEMs; nothing reads the lists); @noble/post-quantum 0.8.0 with curves, hashes and ciphers at 2.5.0 and the TypeScript floor at ^5.7.0, which 0.8.0 requires: from 0.8.0 an ML-DSA or SLH-DSA signature of the wrong length makes verify throw, which the client MCP channel's unwrap now turns into a rejection, as the ACVP/Wycheproof path, the AI-provenance check and the C2PA check already did; the CBOM-format check action's S1 gates 1 and 2: it is tested to send nothing while it validates (a Python audit hook makes every socket, URL or HTTP call raise, and it runs in a namespace with no network where one can be made) and to name no migration, priority, deadline, replacement or advice in its output on this repository's CBOM and on one broken copy per kind of error; the output test found a crash, a file that was not JSON stopping the run with a traceback, and an unreadable file, text that is not UTF-8, text that is not JSON and JSON that is not an object now each print one FAIL line; #22's register row; main merged in, not rebased onto. Every blocking gate passing on 29970841; CI green (20 pass, 2 skipped); merged as e0a17e32 on the owner's approval (its tree that of the green head). |
| #24 | Batch forty-four (the owner's choices of 2026-12-11 and 2026-12-12): the CBOM-format check action's opt-in `mode: japan-rows` (S1 gate 3), which after the format check prints the CC0 row JP-GOV-PQC-2035 (read on 2026-12-11 in the Cybersecurity Strategy of 23 December 2025, part III, section 3 (3), item 2, page 37, and in the interim summary of November 2025) for the components whose file declares a signature, pke, key-agree or kem primitive at `nistQuantumSecurityLevel` 0, inferring nothing from a name, never failing a file and naming no replacement or advice, the default staying the format check alone; the post-deploy link check asking a 404 or 410 again with GET (NIST IR 8547's DOI lands on a server that answers HEAD with 404 and GET with 200), in `web/scripts/link_status.mjs`, which cancels a GET's body once its status is read; the threshold tier on Lattigo v6.3.0 (2026-12-11), the security release that fixed the Gaussian-sampler defect reported here as tuneinsight/lattigo#596, whose three fixes this project's sets were outside by the release's own criteria, the 18 places that named the release by hand held to `go.mod` by a test and the HE parameter-set record no longer naming a release; the GPU tier on `torch 2.15.0+cu134` and `torchvision 0.29.2+cu134`, the not-slow suite giving the same outcome under both tiers on one commit (3,295 passed, 59 skipped); #23's register row. Every blocking gate passing on 5d113f08 and again on 8c4cceb3; CI green (20 pass, 2 skipped); merged as 71c9fb73 on the owner's approval (its tree that of the green head). |
| #25 | Batches forty-five and forty-six, in one pull request (the owner's choices of 2026-12-12 to 2026-12-19): React 19, Vite 8, TypeScript 7 and React Router 8, the JSX-space gate reading the source through Vite 8's `rolldown/parseAst` with its output byte for byte TypeScript 5.9.3's; three advisories out of the lockfiles (semver's GHSA-rfgr-cjwv-66j6 and two yanked crates); `/secure-storage`, ITU-T Y.3808 Appendix I walked in the browser (32 steps, key spent counted, the stored bytes given back after renewal) with its threat-model section; the pairwise mask seeds agreed by ML-KEM-768 as well as X25519, liboqs and noble held to agree first; the DP conversion checked against dp-accounting and the discrete Gaussian audited with DP-Auditorium; the browser's own ML-DSA and ML-KEM as a second implementation (89 checks); the three test harnesses that render React 19 made to exit, all eleven Chrome-starting scripts refusing a busy debugging port and stopping their browser on a signal, and every layout-scan call bounded; the public claims read at their sources on 2026-12-18 (ExSTraQt is ACM SAC '26, Lyu's v3, Polytune's advisory published, the regulatory clock at 38 rows); D1 v2's card published on 2026-12-19, the day given to its authors, with its record, licence rows and a binary-companion class in the shipped-data check; the FHE.org 2027 poster's freeze lifted after its notification; EO 14413's strategy and EO 14412's FAR rule read on 2026-12-19 and re-read on 2026-12-23; the worktree's two symbolic links taken out of the index after CI's setup-python stopped on one, with a test that fails on any tracked link; #24's register row. Every blocking gate passing on d7d26a75 (48 of 48, 2026-12-19 11:41 to 12:30 JST); CI green on 5ea85ae7 (20 pass, 2 skipped); merged 2026-12-19 18:45 JST as 1b7b2074, its tree that of the green head; deployed that evening, after the testbed's own rebuild (bundle index-tvenHuxi.js), the live walk clean on every route, the link check 97 of 98 answering, CSP 0 on 14 routes in the owner's Chrome, and the six finance cards' README republished on the Hub the same evening. |
| #26 | Batch forty-seven (the owner's panel of 2026-12-19): #25's register row; the six finance pins moved to the cards republished that evening on the Hub, README.md the only file that changed in each (the 'Published ceiling' line naming ExSTraQt's venue, ACM SAC '26), with the metrics, the Hub file hashes, the config, the two decision-curve records and the models document's sentence; the FHE.org 2027 poster taken out of the public text (the development guide, the models document, five code comments, four test docstrings, and the freeze test removed), the register's dated history kept; the regulatory clock's RG33 rows, 45 now, each read at its primary source: one row on 2027-03-15 for Apple's, Microsoft's and Chrome's P-256 CA dates, Singapore CSA's 2031 and 2035, ASD's three planning milestones, and one row for EO 14412 sections 5(d) and 6(d) about 2027-03-19, the source check allowing github.com under those two root programs' paths only. Every blocking gate passing on 1a503b7a (48 of 48, 2026-12-19 19:25 to 20:16 JST, the layout scans of /value included); CI green (14 pass, 2 skipped); merged 2026-12-20 00:18 JST as be3e0884, its tree that of the green head; deployed that night (bundle index-BT5w0aVr.js), CSP 0 on 14 routes in the owner's Chrome with the seven new labels on /value, the live walk clean on every route and the link check 101 of 103 answering (one refused a script as before, and gnu.org's GPL page did not answer the script once). |
| #27 | Batch forty-eight (the owner's panel of 2026-12-19): cdxgen and cdx-validate 13.10.1, together, since the report-only cdxgen job and the sbom job's cdx-validate are held to one release (each binary checked against the SHA-256 GitHub's release record gives; 13.10.1 is in GHSA-6pxq-j9q5-f3j9's range, server mode only, which the one-shot job never starts, and a test holds that); on the same copy of web/ cdx-validate scored the CBOM's 18 CISA controls as 13.9.0 did. ExSTraQt's published Table 2, read in ACM's PDF reader on 2026-12-20, gives the rows the ceiling quotes from arXiv:2604.02899v1; the notes say so and the cards do not change. The 5G-NIDD federated card said the masks' seeds were agreed by X25519 'the page's secure aggregation', true of how it was trained and not of the page since #25: corrected, republished on the Hub README.md only (8a59ef0c to cc20e177), its pin moved; #26's register row. Every blocking gate passing on 880e07b9 (48 of 48, 2026-12-20 00:46 to 01:36 JST); CI green (14 pass, 2 skipped); merged 2026-12-20 08:58 JST as d48d9d16, its tree that of the green head; deployed that morning (bundle index-5ly4sGUK.js), CSP 0 on the 14 routes, /feeds/ and the missing-page route in the owner's Chrome, the live bundle carrying the corrected sentence and not the old one, the live walk clean on every route and the link check 101 of 103 answering (the ACM DOI refusing a script as before; gnu.org's GPL page, which neither a script nor the owner's browser reached that morning). |
| #28 | Batch forty-nine (the owner's panel of 2026-12-20): liboqs-python 0.17.0, cryptography 51.0.1 and huggingface-hub 2.8.0 in the Python lock (af4ad9bc; no advisory requires them: liboqs-python 0.17.0, released 2026-12-12, is the binding built for liboqs 0.17.0, which the image builds since #23, so `import oqs` no longer warns of differing minor versions and its constructors raise RuntimeError, not ValueError, when liboqs cannot create the native object; cryptography 51.0.1, 2026-12-03, fixes two Fernet regressions of 51.0.0 and nothing here uses Fernet; huggingface-hub 2.8.0, 2026-12-17, has breaking changes in the hf CLI's jobs and papers commands and nothing here runs them; only those three lock lines moved and the GPU lock is unchanged; @noble/curves and @noble/hashes 2.5.1 are not taken because @noble/post-quantum 0.8.0 pins both at exactly 2.5.0 and 2.5.1's fixes touch nothing the pages run); c2patool 0.29.1 (1274f2b6) on c2pa 0.92.8 and ed25519-dalek 3.0.0, the release RUSTSEC-2026-0620 asked for, CI checking the asset's SHA-256 against GitHub's release record; read with it on 2026-12-20, the twins give every finding pinned on 2026-12-03 (Ed25519 Valid with `signingCredential.untrusted` the only failure; ML-DSA-65's hashes matched and its claim signature `algorithm.unsupported`; no text file read) and its build still leaves out `unstable_plain_text`; scripts/regulatory_clock_changes.py (d8785f83): `--month YYYY-MM` writes a Markdown table of the clock's rows added, changed and removed since the last version before that month, rows from before 2026-12-03 (no id) matched by lane and label; every cell is a row's value or a field's name, the script's own words the column names and one fixed line, and it publishes nothing; on d48d9d16, December: 27 added, 4 changed, 1 removed; #27's register row (0b5b9acb). Every blocking gate passing on 0b5b9acb (48 of 48, 2026-12-20 09:26 to 10:15 JST); CI green (20 pass, 2 skipped); merged 2026-12-20 14:15 JST as a661e71a, its tree that of the green head 0b5b9acb; deployed (bundle index-C47A--Bp.js), the header and walkthrough checks passing, CSP 0 on 14 routes, /feeds/ and the missing-page route in the owner's Chrome, /validations naming c2patool 0.29.1; the live walk clean on every route and the link check 103 checked with 101 answering and 0 broken (the ACM DOI refusing a script as before; gnu.org's GPL page unreachable on the morning of 2026-12-20). |
| #30 | Batch fifty (the owner's choices of 2026-12-20 to 2026-12-23): TypeScript 7.1.2, mermaid 13.0.0 and @xyflow/react 13.1.0, three 0.187.0 and @types/three 0.187.0, torch 2.16.0 (CPU lock 126 packages; GPU lock torch 2.16.0+cu134, torchvision 0.29.2+cu134, 62 packages), papaparse 5.7.2, Polytune 8dc3ae2ea0c5d70345e35a0badbde2cdc99c5545 (0.2.0-alpha.6), docutils 0.23.2, es-toolkit 1.54.0 and hono 4.13.28 in the lockfiles; Pillow 13.0.0 accepted with no fixed release and its ignore/filters until 2027-01-22; T3 read EO 14413's strategy and EO 14412's FAR rule unpublished on 2026-12-23, moved the stamps to 2027-01-15; #28's register row. All blocking gates 18/18 on a479995b, 840fe888 and 371b3f5c; client-only walks clean; deployed 2026-12-23, live walk exit 0, 103 links checked with 101 answering, CSP 0. |
| #31 | Batch fifty-one (the owner's choice of 2026-12-23): three moved from 0.187.0 to 0.188.0 with @types/three 0.188.0; the 2026-12-21 removed classes are unused here and the lighting changes need an environment map or aoMap, neither used; the lockfile, notices and source maps passing; #30's register row. All blocking gates 18/18 on 2ca4f782; CI green (20 pass, 2 skipped); merged 2026-12-24 13:09 JST as f57d7198, its tree that of the green head; deployed 13:17 JST (bundle index-B4vJfECH.js), the header and walkthrough checks passing, the link check 103 checked with 101 answering and 0 broken. The full live walk failed that run on finance_aml's six html-to-image stylesheet console errors; four of five focused finance reruns passed and one failed (intermittent), the scan skipped by #32. |
| #32 | Batch fifty-two (the owner's choice of 2026-12-24): html-to-image's font scan skipped in frame capture and PNG export, so the intermittent finance_aml stylesheet console errors that had failed #31's full live walk are out of those two paths; #31's register row (one commit, d5d31777). Merged 2026-12-24 20:38 JST as 7103bc7d. |
| #33 | The DeFi liquidation card's 95% interval is corrected: the 2,253 liquidated borrows cluster into 226 accounts (one account is 29.6% of the positives), so the row-wise bootstrap understated the uncertainty and its above/below ordering of the two arms is withdrawn. The account-wise recount (cluster bootstrap by account, day and week) is frozen in docs/measurements/defi-qcnn-aave-v3-accountwise-2026-12-26.json, reproduced from the CSV by scripts/recount_defi_qcnn_accountwise.py; the card and page JSON state the interval basis and the account clustering, drawn by whole accounts seed 19 widens to about 0.019 to 0.16 and the no-entanglement difference includes zero, and the test column now says the interval resamples borrows independently; tests/test_r86_defi_qcnn_accountwise.py added; #32's register row. Merged 2026-12-27 09:18 JST as 54074fbb. |
