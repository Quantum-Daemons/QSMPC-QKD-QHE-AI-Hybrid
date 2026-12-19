"""The per-use-case model registry — the single source of truth for what runs where.

Every use case has up to three model tiers, and the *relationship between them* is the point:

  T1 ``crypto``    the FHE/MPC-feasible student. Small because homomorphic evaluation is
                   cost-bounded **at the operating point this demo targets**: a single device, in a
                   browser tab, evaluating CKKS through node-seal - SEAL compiled to WASM,
                   single-threaded, under WASM32's 4 GiB address space (`clientFHE.ts`).

                   The scoping matters and an earlier revision of this line lacked it, claiming
                   homomorphic evaluation "is, and will remain, cost-bounded". That does not survive
                   2026: Park et al. (arXiv:2601.18511v2, 2026-06-17) run Llama-3-8B end to end under
                   CKKS, 128 encrypted tokens in 20 s for summarisation and 18 s/token generation - on
                   **eight** NVIDIA RTX PRO 6000 GPUs. This project owns one of that GPU model and its
                   FHE default is TenSEAL on CPU, while the artifact that has to run is one
                   single-threaded WASM tab, so that result sits far outside this operating point;
                   no measurement here puts a number on the gap. A 115-parameter logistic regression
                   is not a compromise here; it is the class of model that closes at this operating
                   point. State the operating point, not a prediction about the field - the scoped
                   claim is falsifiable and the unscoped one was already false.

                   AND IT DOES NOT HOLD FOR EVERY USE CASE. Round 32 found the citation that falsifies
                   it for genomics specifically: Knight et al., Cell Reports Methods 6(1):101271
                   (2026-01-26), run polygenic risk scoring under HE over **110,000 SNPs** and describe
                   it as "practical to use on a single CPU" - roughly 700x the 158 variants this
                   project scores. So `genomics.prs` is not small because homomorphic evaluation is
                   expensive. It is small because PGS000783 HAS 162 variants, which is a property of
                   Kachuri et al. 2020 (and of Graff et al. 2021, whose variants it re-weights) and not
                   of CKKS.

                   The cost argument survives where the model is not a bare dot product - finance,
                   medical and satellite all evaluate something with depth. Applying it to a linear
                   score was the kind of generalisation that reads as rigour and understates what the
                   architecture can do.

                   The primary source for depth being the binding cost is ATLAS (arXiv:2607.23478,
                   2026-07-26), which measures it directly for homomorphic transformer inference.
                   Cited HERE rather than only in references/REFERENCES.md because that file claimed
                   this docstring rested on a secondary systematisation (IACR ePrint 2026/935) when
                   Round 31 had already removed that citation from this file - a reference added for a
                   code site that was never updated to use it.

                   A preprint that argued depth could be decoupled from the modulus chain, Trimming
                   (arXiv:2608.00375, 2026-08-01, no experiments), was withdrawn by its author on
                   2026-09-09 (its v2), so it is not cited as a direction any more; it never named
                   ATLAS, and reading it against ATLAS was this project's own.
  T2 ``industry``  the real literature model for that industry, trained locally and published to
                   the Hugging Face Hub as safetensors + ONNX (fp32 server / int8 browser).
  T3 ``large``     models too big to run under encryption at all — served remotely or in-browser
                   via WebGPU, and labelled as plaintext.

Two measured numbers tie T1 to T2, and they come from different places.

  * OFFLINE, at training time: ``crypto_fidelity`` (``agreement`` and the metric delta recorded in
    ``models/metrics.json``) is how often the student reproduces the plaintext teacher's decision
    on a held-out split, and how much task metric that costs. Both predictions are computed in
    plaintext, so this measures the distillation, not the encryption.
  * PER RUN, in the browser: ``encrypted_agreement`` is how often the CKKS evaluation of the model
    the page encrypts reproduces that same model's plaintext top-1 decision over the rows it scores.
    That is what CKKS noise costs. It is not student against teacher.

Neither number bounds what private inference costs in general. A metric lost to the student is the
cost of the student this project chose (exact encrypted tree-ensemble inference exists), not of
encryption itself.

Two kinds of number live here and they must not be confused:

  * **Literature baselines** are constants with a citation. They are what a re-implementation is
    trying to beat or match, and they are checked into this file with their source.
  * **Achieved metrics** are produced by a training run and written to ``models/metrics.json``
    by ``qsh.models.train``. They are NEVER written here by hand. If a model has not been trained,
    :attr:`ModelSpec.achieved` is ``None`` and the UI must say so rather than print a placeholder.

This module feeds ``qsh.config.frontend_config()`` so the SPA reads the same repo ids, revisions,
baselines and licences the backend uses. No model id, URL or metric may be hard-coded in the web app.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

#: Hugging Face namespace the T2 artefacts are published under.
HF_NAMESPACE = "Daemons-Q"

#: Where ``qsh.models.train`` writes achieved metrics. Small, git-tracked, machine-written.
METRICS_PATH = Path(__file__).resolve().parents[3] / "models" / "metrics.json"


# --------------------------------------------------------------------------- #
#  Value objects
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DatasetSpec:
    """Provenance and licence for the data a model was trained on.

    ``publishable`` gates whether trained weights may be pushed to a PUBLIC Hub repo. The Hub grants
    every user a "perpetual, irrevocable, worldwide, royalty-free, non-exclusive" licence over public
    repo content, so a licence mistake cannot be walked back. Anything not clearly commercial-OK stays
    private/local, and that decision is recorded here rather than in a person's memory.
    """

    name: str
    licence: str
    url: str
    licence_checked: str          # ISO date the licence text was last read at ``url``
    publishable: bool             # may derived weights go to a PUBLIC HF repo?
    notes: str = ""
    #: The credit line CC BY requires wherever the data, or a model trained on it, is published.
    #:
    #: SEPARATE FROM ``notes`` because the two have different audiences and different force. ``notes``
    #: is this project's own adjudication and does not leave Python -- ``frontend_models()`` exports
    #: name/licence/url/publishable and nothing else, so a visitor to a use-case page saw
    #: "OPS-SAT-AD -- CC BY 4.0 [source]" and no author at all. That is a licence condition going
    #: unmet on a public site, not an untidy caption. This field is threaded to the browser, to the
    #: Hugging Face model card and to the evaluation sample's provenance, which are the three places
    #: a reader meets the data.
    #:
    #: Defaulted to "" so no call site breaks, but every CC BY corpus here carries one and adding a
    #: fifth without one should look wrong: this project's single most-repeated defect is a fix that
    #: reached one of two twins, and a per-dataset obligation is exactly that shape.
    attribution: str = ""


@dataclass(frozen=True)
class MetricSpec:
    """The metric a model is judged on, plus the published numbers it is measured against.

    ``name`` is deliberately explicit (``minority_class_f1``, not ``f1``; ``event_wise_f0_5``, not
    ``f1``). Four of the five industries here have a well-documented failure mode where the
    aggregate metric looks excellent while the class that matters is broken, so the UI prints the
    specific metric and, where one exists, the misleading aggregate right next to it.
    """

    name: str
    display: str
    baseline: float | None            # the published number a re-implementation should beat
    baseline_source: str
    ceiling: float | None = None      # best credible published number (not necessarily reachable)
    ceiling_source: str = ""
    companion: str = ""               # the aggregate metric to show alongside, to expose the gap
    #: What the companion is, when it is not an aggregate of this model's own predictions. The card's
    #: generic sentence says the aggregate can look healthy while the class that matters is not, which is
    #: false of a published figure shown for comparison (Round 86).
    companion_note: str = ""
    higher_is_better: bool = True
    #: Set when the measured figure and ``baseline`` share a metric NAME but are not the same
    #: measurement, so a bar chart placing them side by side is comparing protocols rather than
    #: methods. ``MeasuredAgainstPublished`` renders this under the plot and marks the published bar;
    #: empty means the caption's like-for-like claim stands.
    #:
    #: Explicit per model, NOT inferred from the presence of a note field: ``sample_size_note`` reads
    #: as a warning on ``satellite_comms.telemanom`` and as a REASSURANCE on ``telecom_ids.nidd``, so
    #: keying off it would suppress a valid comparison and is the two-fields-one-word trap again.
    comparison_caveat: str = ""


@dataclass(frozen=True)
class ArtifactSpec:
    """One file inside a Hub repo."""

    path: str                     # path within the repo, e.g. "onnx/model_int8.onnx"
    fmt: str                      # "onnx" | "safetensors" | "json"
    precision: str                # "fp32" | "int8" | "none"
    serves: str                   # "browser" | "server" | "both"


@dataclass(frozen=True)
class ModelSpec:
    usecase: str
    tier: str                     # "t1_crypto" | "t2_industry" | "t3_large"
    key: str                      # stable id, unique across the registry
    label: str
    architecture: str
    params: int | None            # None when not a parametric model (e.g. a PRS weight vector)
    dataset: DatasetSpec
    metric: MetricSpec
    artifacts: tuple[ArtifactSpec, ...] = ()
    hf_repo: str | None = None    # None => not published (T1 students are computed, not downloaded)
    hf_revision: str | None = None  # pin a 40-char commit sha before any browser fetch
    # Set when a retrain superseded a published artefact: the sha that WAS pinned, kept so the UI can
    # say "retrained since publication, needs republishing" instead of the identical-looking "never
    # pinned". See train.record_metrics for why a retrain must not carry its old pin forward.
    hf_revision_stale: str | None = None
    # Non-empty when a published model's pin was retired ON PURPOSE and it is not to be republished as it stands,
    # and this is why (Round 86: the satellite student, to be replaced rather than re-published). Without it an
    # unpinned published model is a retrain still owing its republish, which the pin gate refuses.
    pin_withdrawn_reason: str = ""
    runs_encrypted: bool = False
    # Non-empty when the model publishes NO browser evaluation sample on purpose, and this is why.
    # The browser reads it and does not request `eval_sample.json`, which until Round 71 it fetched
    # from the Hub on every satellite run and logged as a 404 - an absence decided in Round 21 that
    # read in the console like a missing file.
    eval_sample_reason: str = ""
    # Which split the published evaluation sample was drawn from, and how, in the words the run log
    # prints. Declared per model since Round 71, because the log said "held-out" for every model
    # while two samples were drawn from the whole corpus, training rows included: the finance
    # teacher's 8,192 rows (and so the student's, which reuses them) and Telemanom's 128 windows.
    # scripts/prep_model_inputs.py writes this into the sample it builds, so the file and the page
    # say the same thing.
    eval_split: str = ""
    notes: str = ""

    @property
    def hf_repo_id(self) -> str | None:
        return f"{HF_NAMESPACE}/{self.hf_repo}" if self.hf_repo else None

    def artifact(self, serves: str, precision: str) -> ArtifactSpec | None:
        for a in self.artifacts:
            if a.precision == precision and a.serves in (serves, "both"):
                return a
        return None


# --------------------------------------------------------------------------- #
#  Datasets
# --------------------------------------------------------------------------- #
# Licences below were read at the URL given on the date given. Re-read before any public push:
# PGS Catalog in particular is per-score, and IGSR explicitly disclaims blanket openness.
DS_AMLWORLD = DatasetSpec(
    name="IBM AMLworld HI-Small",
    licence="CDLA-Sharing-1.0",
    url="https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml",
    licence_checked="2026-08-03",
    publishable=True,
    # CDLA-Sharing-1.0 section 3.1 requires the notices to travel with the data. Trained weights are Results under that
    # licence (sections 1.11 and 3.5, `DATA_LICENSES.md`), so on a model card this credit is a courtesy. Empty until Round 51, alongside `DS_ESA_ADB` - the two corpora whose
    # licences are NOT spelled `CC-BY-4.0`, which is exactly what Round 49's backfill matched on.
    attribution=(
        "Altman et al., 'Realistic Synthetic Financial Transactions for Anti-Money Laundering "
        "Models', NeurIPS 2023 Datasets and Benchmarks. Data: IBM Transactions for Anti-Money "
        "Laundering (AML), CDLA-Sharing-1.0."
    ),
    notes=(
        "5M transactions, 515K accounts, ~1 laundering transaction in 981. NeurIPS 2023 D&B. "
        "SYNTHETIC: IBM generates it with a multi-agent virtual-world model and states 'Everything is "
        "synthetic'; the paper is titled 'Realistic Synthetic Financial Transactions for AML Models'. "
        "Chosen for its calibration to real transaction statistics and its CDLA-Sharing terms, not "
        "because it is real data. No real laundering-labelled corpus under a permissive licence was found "
        "(2026-11-22): Elliptic and Elliptic2 are CC BY-NC-ND 4.0, and the one real bank set found is GPL-3.0 "
        "with differentially private PCA features (arXiv:2507.08835). "
        # Round 86, measured by scripts/measure_finance_test_window_tail.py; the numbers are held to that
        # measurement by tests/test_r86_finance_tail.py.
        "THE TEST WINDOW RUNS PAST THE DATA: HI-Small holds ten days, September 1-10, 2022 (IBM's dataset "
        "card), and the last 30 percent of its transactions in time order run to September 18. The 1,108 "
        "rows dated September 11-18 are there, the dataset's creator explains, so that laundering patterns "
        "begun earlier can complete; 655 of them are laundering, 28.2% of the test window's 2,321 positives. "
        "Without them the window's rate is 0.109 percent rather than 0.152, the teacher's minority-class F1 "
        "0.5499 rather than 0.6161 and its AUPRC 0.5408 rather than 0.6428, and the CKKS student's F1 "
        "0.2083 rather than 0.3088. The published 60/20/20 split's test set carries the same 1,108 rows "
        "(docs/measurements/finance-test-window-tail-2026-11-11.json). A rule with no learning in it, flagging every "
        "transfer dated after September 10, has minority-class F1 0.382 on this window (655 of its 1,108 flags are "
        "laundering); Relvas and Bernardo (arXiv:2611.18914v1, 2026-11-13) report 0.482 for the same rule on Multi-GNN's "
        "day split, whose test starts on day 8."
    ),
)
DS_PAYSIM = DatasetSpec(
    name="PaySim (Kaggle ealaxi/paysim1)",
    licence="CC-BY-SA-4.0",
    url="https://www.kaggle.com/datasets/ealaxi/paysim1",
    licence_checked="2026-08-03",
    publishable=False,
    notes=(
        "Retained for the bundled browser demo sample only. Whether ShareAlike propagates from a "
        "training set to model weights is legally unsettled, so PaySim-derived weights are NOT "
        "published; AMLworld (CDLA) is the publishable finance model. The dataset's description "
        "says its four balance columns must not be used for fraud detection, because fraudulent "
        "transactions are cancelled, so the demo's linear model reads no feature built from them "
        "(PAYSIM_EXCLUDED_FEATURES below)."
    ),
    # CC BY-SA 4.0 asks for the credit wherever the data is shared, and the repository shares it in
    # data/finance/paysim_sample.tsv and the browser's paysim_sample.json (Round 84: the field was
    # empty, and the attribution gate, which read only the datasets attached to a model, missed it).
    attribution=(
        "E. A. Lopez-Rojas, A. Elmir and S. Axelsson, 'PaySim: A financial mobile money simulator "
        "for fraud detection', 28th European Modeling and Simulation Symposium (EMSS), Larnaca, "
        "Cyprus, 2016. Data: Kaggle ealaxi/paysim1."
    ),
)

#: The eight columns of the bundled PaySim sample, `data/finance/paysim_sample.tsv`, in file order.
#: Since Round 84 no shipped model reads all eight; the finance QCNN artifact (`models/qcnn_finance`)
#: was the last, until its retrain on PAYSIM_MODEL_FEATURES, and since Round 86's batch 6 it reads no PaySim
#: column at all (the AMLworld circuit; see PAYSIM_MODEL_FEATURES below). The names are this project's AML-style
#: labels for quantities computed from PaySim fields by `scripts/prep_real_kaggle_data.py`
#: (`_paysim_features`); PaySim records no geography and no device.
PAYSIM_SAMPLE_COLUMNS: tuple[str, ...] = (
    "amount", "velocity_24h", "cross_border", "night_tx",
    "new_payee", "amount_zscore", "device_risk", "geo_mismatch",
)

#: The four columns the demo's linear model reads (the bundled PaySim surrogate, the full deployment's
#: `usecases/finance_aml` model, which the finance page encrypted for its one-row step and explained with exact
#: linear SHAP until F7b, 2026-11-25, when F7b's square network on AMLworld rows took both; the page's federated
#: step still trains on the PaySim sample), each with what it is in PaySim's terms. The finance QCNN artifact
#: (`models/qcnn_finance`) read the same four, one per wire, from Round 84 until Round 86's batch 6, when it became
#: the AMLworld circuit of the pre-registered comparison, which reads eight of AMLworld's inputs (its `feature_names`).
PAYSIM_MODEL_FEATURES: dict[str, str] = {
    "amount": "log(1 + amount), the transaction amount in local currency",
    "cross_border": ("1 if the PaySim transaction type is TRANSFER or CASH_OUT, else 0; PaySim records "
                     "no geography, and its fraudulent agents transfer funds to another account and "
                     "then cash out"),
    "night_tx": ("1 if the PaySim step (one simulated hour) falls in hours 0 to 5 of its day, else 0; "
                 "PaySim gives step 0 no clock time, so reading those hours as night assumes it is midnight"),
    "new_payee": ("1 if the transaction is the first row of the PaySim file to name its destination "
                  "account, else 0"),
}

#: The four it does not read, and why. Fitted with the first two, the model's largest weight was
#: `device_risk` (-3.06 on the standardised column), so its explanation credited the label leak.
PAYSIM_EXCLUDED_FEATURES: dict[str, str] = {
    "device_risk": ("1 if newbalanceOrig differs from oldbalanceOrg - amount by more than 0.01; built "
                    "from PaySim's origin balance columns, which the dataset's description says must "
                    "not be used for fraud detection because fraudulent transactions are cancelled"),
    "geo_mismatch": ("|amount - (newbalanceDest - oldbalanceDest)| / (amount + 1), clipped to [0, 1]; "
                     "built from PaySim's destination balance columns, which the dataset's "
                     "description says must not be used for fraud detection for the same reason"),
    "amount_zscore": "a z-score of log(1 + amount), so an affine copy of `amount`",
    "velocity_24h": ("prior transactions by the same origin account within 24 steps; non-zero in 2 "
                     "of the 4,000 rows of the bundled sample, and in none of the 400 the browser ships"),
}

#: The statement the first two exclusions rest on: the note in the Kaggle description of
#: ealaxi/paysim1, quoted with its whitespace normalised (read 2026-10-31 from the dataset's
#: Croissant metadata, https://www.kaggle.com/datasets/ealaxi/paysim1/croissant/download).
PAYSIM_BALANCE_WARNING = (
    "Transactions which are detected as fraud are cancelled, so for fraud detection these columns "
    "(oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest) must not be used."
)
DS_BREASTMNIST = DatasetSpec(
    name="MedMNIST v2 BreastMNIST",
    licence="CC-BY-4.0 asserted by MedMNIST; the BUSI authors publish no licence",
    url="https://medmnist.com/",
    licence_checked="2026-10-26",
    publishable=True,
    notes=(
        "780 images at 28x28, MedMNIST's smallest size; also the corpus of this project's three encrypted BreastMNIST "
        "models. "
        "TWO problems, both upstream of MedMNIST, both checked 2026-08-10. "
        "LICENCE: MedMNIST licenses ITSELF CC BY 4.0, but BreastMNIST is a resize of BUSI "
        "(Al-Dhabyani et al., Data in Brief 28:104863, 2020) and the CC BY there attaches to the "
        "ARTICLE - PMC carries 'This is an open access article under the CC BY license' and states "
        "no separate licence for the data, while the dataset host (scholar.cu.edu.eg) asks only "
        "'If you use this dataset, please cite'. A citation request is not a grant. CHECKED AGAIN "
        "2026-10-26 at every source the authors publish: the host page asks the same in every "
        "capture from 2021 to 2026; the article's supplements hold the Baheya Hospital ethics "
        "committee's approval to publish the dataset publicly and the waiver of consent, and no "
        "licence; the authors made no repository deposit; and every Kaggle mirror carries a licence "
        "its uploader chose, none of them an author. So the BUSI authors publish no licence: the "
        "data was released publicly with no terms, and the only licence anyone states is "
        "MedMNIST's CC BY 4.0 for its derived dataset. The five Hub repos trained on it stay public on that "
        "basis, by decision (2026-10-26). That differs from CIC-IDS2017, declined, and ImageNet, "
        "dropped: their providers state conflicting or restrictive terms, and BUSI's state none. "
        "CONTAMINATION: Pawlowska, Karwat & Zolek (Letter to the Editor, Data in Brief 48:109247, "
        "2023-05-19; PMC10293973, read 2026-10-31) report that 155 images are copies of other images "
        "in the collection, 19% of its 780 (the duplicated cases their Appendix B lists come to 235 "
        "items), that eight lesion images appear in both the benign and the malignant sets, and that "
        "70 images, more than 8%, 'show other structures than the breast' (their Table B3 lists them "
        "as suspected axilla images); they warn of train/test leakage. MEASURED HERE "
        "on the actual npz rather than assumed: at 28x28 exactly ONE pair survives as a pixel-exact "
        "duplicate - train[115] label=0 (MALIGNANT) and test[76] label=1 (BENIGN). The same image, "
        "trained as malignant and scored as benign. That is 1 of 156 test images, 0.64%, which the "
        "model cannot get right and which no amount of training fixes. Loosening to RMSE<=0.05 "
        "finds 216 near-duplicate pairs, 120 crossing a split boundary and 6 both crossing AND "
        "contradicting. Measured again on 2026-11-30 by Pearson correlation "
        "(docs/measurements/breastmnist-near-duplicates-2026-11-30.json): 52 of the 156 test images have a "
        "near-duplicate at r >= 0.98 among the training and validation images (48 among the training images alone), "
        "and 145 of the 546 training images have another; without those 52 the two published models measured there "
        "move by at most 0.0021 in AUC."
    ),
    # Both layers, because the corpus is a derivative and CC BY credit runs through to the source.
    # The second sentence is not decoration: the licence note above records that the upstream grant
    # is what is actually unverifiable, so naming BUSI is what lets a reader check that for
    # themselves rather than take this project's word for it.
    # MedMNIST asks for BOTH papers to be cited (its README's citation section): v2 and the v1
    # conference paper.
    attribution=(
        "Yang, Shi, Wei, Liu, Zhao, Ke, Pfister & Ni, 'MedMNIST v2 - A large-scale lightweight "
        "benchmark for 2D and 3D biomedical image classification', Scientific Data 10:41 (2023), "
        "and Yang, Shi & Ni, 'MedMNIST Classification Decathlon: A Lightweight AutoML Benchmark "
        "for Medical Image Analysis', IEEE ISBI 2021; CC BY 4.0. BreastMNIST is derived from "
        "Al-Dhabyani, Gomaa, Khaled & Fahmy, 'Dataset of breast ultrasound images', Data in Brief "
        "28:104863 (2020)."
    ),
)
#: LIDC-IDRI (Round 86, batch 4): the 3D nodule student's corpus. The licence, the citations and the acknowledgement were
#: read on TCIA's collection page on 2026-11-25; the fetch and its checks are `docs/measurements/lidc-stream-2026-11-24.json`.
DS_LIDC_IDRI = DatasetSpec(
    name="LIDC-IDRI (The Cancer Imaging Archive)",
    licence="CC-BY-3.0",
    url="https://www.cancerimagingarchive.net/collection/lidc-idri/",
    licence_checked="2026-11-25",
    publishable=True,
    notes=(
        "Thoracic CT of 1,010 patients with lesions marked by up to four radiologists; TCIA states CC BY 3.0 for the "
        "images and for the radiologists' annotations, and asks for the data citation with its DOI, the publication "
        "citation and the NCI and FNIH acknowledgement (its collection page, read 2026-11-25). This project fetched the 883 CT "
        "series of the 875 patients whose scans hold at least one nodule cluster (215,912 files) through TCIA's REST "
        "interface, every file checked against TCIA's MD5 and every series against its image count, the training "
        "patients' series twice "
        "(`docs/measurements/lidc-stream-2026-11-24.json`). One 28 mm crop at 1 mm per pylidc cluster of the readers' "
        "marks (Hancock and Magnan, Journal of Medical Imaging 3(4), 044504, 2016); the label is the readers' median "
        "malignancy rating, above 3 malignant and below 3 benign, exactly 3 left out: a rating, not a diagnosis. The split "
        "is by patient, drawn once from the records before any image was fetched "
        "(`docs/measurements/medical-nodule3d-split.json`)."
    ),
    attribution=(
        "Armato III, S. G., et al. (2015). Data From LIDC-IDRI [Data set]. The Cancer Imaging Archive. "
        "doi:10.7937/K9/TCIA.2015.LO9QL9SX; Armato et al., 'The Lung Image Database Consortium (LIDC) and Image Database "
        "Resource Initiative (IDRI)', Medical Physics 38(2), 915-931 (2011), doi:10.1118/1.3528204. The authors "
        "acknowledge the National Cancer Institute and the Foundation for the National Institutes of Health, and their "
        "critical role in the creation of the free publicly available LIDC/IDRI Database used in this study."
    ),
)
#: NIH ChestX-ray14 (Round 86): the medical page's chest X-ray federation, and its FedAvg ResNet-18 prepared for the Hub.
#: Every figure in the notes is this project's (`docs/measurements/cxr-fl-2026-11-14.json`) or read in full at the source
#: (`references/chest-xray-fl-prior-work.md`).
DS_NIH_CXR14 = DatasetSpec(
    name="NIH ChestX-ray14",
    licence="NIH ChestX-ray14 terms; no restrictions on use, attribution requested",
    url="https://nihcc.app.box.com/v/ChestXray-NIHCC",
    licence_checked="2026-11-14",
    publishable=True,
    notes=(
        "112,120 frontal chest radiographs of 30,805 patients from the NIH Clinical Center, as 1024 px PNGs, with 14 "
        "findings mined from the radiology reports by natural-language processing (Wang et al., CVPR 2017). NIH's FAQ, "
        "question 4, read in the Box viewer on 2026-11-14: the usage of the data set is unrestricted, and a link to the "
        "download site, an acknowledgement of the NIH Clinical Center and a citation of the CVPR 2017 paper are asked; "
        "the README asks for the citation. The optional MAPLEZ labels in the same folder are CC BY-NC 4.0 and are not used. LABELS: mined from the "
        "reports, not read from the images; a radiologist re-reading 50 images per finding put Effusion's positive "
        "predictive value at 70 to 74% (Oakden-Rayner, Academic Radiology 27:106, 2020). DUPLICATES: 25 groups of "
        "pixel-identical images, three of them across the official split, among them the ten pairs NIH's change log of "
        "2026-10-09 lists; training drops 26 images, 19 from train_val and 7 from the test list, so the test figures "
        "are on 25,589 of its 25,596 images. VIEW: AP films, typically taken at the bedside, carry more effusion "
        "than PA films, and the test split more than train_val (AP 20.0% and PA 15.8% against 12.6% and 8.6%)."),
    attribution=(
        "NIH Clinical Center, ChestX-ray14, https://nihcc.app.box.com/v/ChestXray-NIHCC. Wang X, Peng Y, Lu L, Lu Z, "
        "Bagheri M, Summers RM. ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised "
        "Classification and Localization of Common Thorax Diseases. CVPR 2017. The data is provided by the NIH Clinical "
        "Center."),
)
#: The genomics score since Round 86's batch 6 (the owner's choice of 2026-11-26): PGS000783, PGS000072's
#: variants with the inverse-variance weights of Kachuri et al. 2020. The record keeps its old name because every
#: reader of it means "the score the page scores".
DS_PGS_CATALOG = DatasetSpec(
    name="PGS Catalog score PGS000783",
    licence=("CC-BY-3.0-IGO (the score's source publication, Kachuri et al. 2020); the PGS Catalog record adds "
             "the EMBL-EBI Terms of Use"),
    url="https://www.pgscatalog.org/score/PGS000783/",
    licence_checked="2026-11-26",
    # Cleared for publication with credit: CC BY 3.0 IGO on the article page, read 2026-11-26 (Crossref's
    # metadata records CC BY 4.0, which the article page does not). `genomics.prs` has no Hub repo; the weights
    # ship with the page.
    publishable=True,
    notes=(
        "The score's licence is its publication's: PGS000783 (CC_Breast_IV) is a breast-cancer score of Kachuri "
        "et al., Nat Commun 11:6084 (2020), whose article page states CC BY 3.0 IGO (read 2026-11-26; Crossref's "
        "metadata records CC BY 4.0, which the article page does not). The Catalog's method is '162 variants from "
        "Graff et al (PGS000072) with inverse variant weights': the 162 of PGS000072's 187 variants that reached "
        "P < 5e-8 in the BCAC meta-analysis (Michailidou et al., Nature 551:92-94, 2017; GWAS Catalog GCST004988), "
        "each weighted by beta/SE, its log odds ratio there over that estimate's standard error, as the article's "
        "PRS_IV. The weights are numbers the article publishes in its Supplementary Data 1, and the authors "
        "deposited the score in the Catalog; BCAC's term not to repost its summary results to a third-party "
        "website binds those who download them from BCAC, which this project did not (BCAC's summary-results "
        "page, read 2026-11-26; this project's reading, not legal advice). The PGS Catalog REST "
        "record (read 2026-11-26) asks users to cite the score and observe 'any licensing restrictions set by the "
        "authors', with the EMBL-EBI Terms of Use for the rest. The scoring file carries no '#license' line; its "
        "'#citation' line names the Nat Commun article. The bundled file's first line, written by this project, "
        "records all of this; `scripts/train/genomics_prs.py` re-reads it at run time (`audit_licence()`). "
        "The article licenses its content 'as long as you give appropriate credit to the World Health Organization' "
        "(two authors are at IARC, WHO's cancer agency), so every credit for the score names WHO; the same "
        "paragraph reserves any other use of WHO's name or logo to a separate written licence, so nothing else here "
        "uses either and no credit implies WHO's endorsement (read 2026-11-26; until then this record said nothing "
        "here used an intergovernmental organisation's name, and the credit left WHO out). PGS000072 (CC BY 4.0), which the page scored from Round 84, is retired and kept; "
        "PGS000004 (PRS313) is not used: its weights appear only in the supplementary data of an article licensed "
        "CC BY-NC-ND 4.0, and none of them is in the repository."
    ),
    # CC BY 3.0 IGO s.4(b): the author, the title, the URI and, for an adaptation, a credit for the use. The
    # Catalog's own citation is the one `/rest/info` names; IGSR asks for the 1000 Genomes consortium paper; BCAC
    # is credited for the meta-analysis the weights come from.
    attribution=(
        "Score: Kachuri L, Graff RE, Smith-Byrne K, Meyers TJ, Rashkin SR, Ziv E, Witte JS, Johansson M, "
        "'Pan-cancer analysis demonstrates that integrating polygenic risk scores with modifiable risk factors "
        "improves risk prediction', Nat Commun 11:6084 (2020), doi:10.1038/s41467-020-19600-4, (c) 2020 The "
        "Author(s), CC BY 3.0 IGO (https://creativecommons.org/licenses/by/3.0/igo/), with credit to the World Health "
        "Organization as that licence's terms on the article ask, which implies no endorsement by it; its weights as the PGS Catalog distributes them "
        "(PGS000783), from the Breast Cancer Association Consortium (BCAC) meta-analysis of Michailidou K et al., "
        "'Association analysis identifies 65 new breast cancer risk loci', Nature 551:92-94 (2017), "
        "doi:10.1038/nature24284. PGS Catalog: Lambert, Wingfield et al., 'Enhancing the Polygenic Score Catalog "
        "with tools for score calculation and ancestry normalization', Nat Genet 56:1989-1994 (2024), "
        "doi:10.1038/s41588-024-01937-x. Genotypes: The 1000 Genomes Project Consortium, 'A global reference for "
        "human genetic variation', Nature 526:68-74 (2015), doi:10.1038/nature15393. Changes: 158 of the 162 "
        "variants are scored, with their weights unchanged; the 4 that Ensembl's 1000 Genomes phase 3 records do "
        "not resolve are left out (DATA_LICENSES.md section 4)."
    ),
)
#: PGS000072, the genomics score from Round 84 to Round 86's batch 6, RETIRED on the owner's choice of 2026-11-26
#: for PGS000783 (`DS_PGS_CATALOG`, above). Kept, with its scoring file, its dosage slice (the source of PGS000783's)
#: and its browser payload, moved out of `web/public/` to `data/genomics/pgs000072_prs_retired.json` so the page no
#: longer serves it, so its licence record stays checked and dated while its files are in the tree; referenced by no
#: ModelSpec.
DS_PGS000072 = DatasetSpec(
    name="PGS Catalog score PGS000072",
    licence=("CC-BY-4.0 (the score's source publication, Graff et al. 2021); the PGS Catalog record "
             "adds the EMBL-EBI Terms of Use"),
    url="https://www.pgscatalog.org/score/PGS000072/",
    licence_checked="2026-10-31",
    # The weights are cleared for publication with credit: CC BY 4.0 on the version of record (Crossref
    # `vor` and `tdm`, Europe PMC "cc by", read 2026-10-31). `genomics.prs` still has no Hub repo; the
    # weights ship with the page instead.
    publishable=True,
    notes=(
        "The score's licence is its publication's: PGS000072 (CC_Breast) is the breast-cancer score "
        "of Graff et al., Nat Commun 12:970 (2021), whose article is CC BY 4.0; the article lists the "
        "187 variants in its Supplementary Data 2 and weights each by the log odds ratio its source "
        "GWAS reported, and the Catalog's weights are those log odds ratios. The PGS Catalog REST record (read 2026-10-31) asks users to cite "
        "the score and observe 'any licensing restrictions set by the authors', with the EMBL-EBI "
        "Terms of Use for the rest. The scoring file itself carries no '#license' line, and its "
        "'#citation' line names the bioRxiv preprint (doi:10.1101/2020.01.18.911578), for which "
        "Crossref and Europe PMC record no licence; Europe PMC links it as the preprint of the "
        "Nat Commun article, and the Catalog's publication record PGP000050 is that article. The "
        "bundled file's first line, written by this project, records all of this; "
        "`scripts/train/genomics_prs.py` re-reads it at run time (`audit_licence()`). PGS000004 "
        "(PRS313) is not used: its weights appear only in the supplementary data of an article "
        "licensed CC BY-NC-ND 4.0, and none of them is in the repository."
    ),
    # CC BY 4.0 s.3(a)(1): credit, a link to the licence, and an indication of changes. The Catalog's
    # own citation is the one `/rest/info` names; IGSR asks for the 1000 Genomes consortium paper.
    attribution=(
        "Score: Graff RE, Cavazos TB, Thai KK et al., 'Cross-cancer evaluation of polygenic risk "
        "scores for 16 cancer types in two large cohorts', Nat Commun 12:970 (2021), "
        "doi:10.1038/s41467-021-21288-z, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/); "
        "its weights as the PGS Catalog distributes them (PGS000072). PGS Catalog: Lambert, "
        "Wingfield et al., 'Enhancing the Polygenic Score Catalog with tools for score calculation "
        "and ancestry normalization', Nat Genet 56:1989-1994 (2024), doi:10.1038/s41588-024-01937-x. "
        "Genotypes: The 1000 Genomes Project Consortium, 'A global reference for human genetic "
        "variation', Nature 526:68-74 (2015), doi:10.1038/nature15393. Changes: 183 of the 187 "
        "variants are scored, with their weights unchanged; the 4 that Ensembl's 1000 Genomes "
        "phase 3 records do not resolve are left out (DATA_LICENSES.md section 4)."
    ),
)
#: Referenced by no ModelSpec and that is correct rather than dead: the genomics bundled sample
#: carries BOTH published PGS weights and 1000 Genomes genotypes, and a sample maps to one
#: DatasetSpec, so BUNDLED_DEMO_SAMPLES names the PGS Catalog entry. This record exists so the
#: genotype half's licence caveat stays checked and dated rather than living only in prose.
DS_1000G = DatasetSpec(
    name="1000 Genomes phase 3 (IGSR)",
    licence="open access, but not public domain",
    url="https://www.internationalgenome.org/IGSR_disclaimer",
    licence_checked="2026-10-31",
    publishable=False,
    notes=(
        "IGSR: 'restrictions on different pieces of data within IGSR and rights claimed on pieces of "
        "data vary'; no licence instrument attaches to the genotypes, which the participants consented "
        "to release openly. Per-sample genotypes ARE redistributed, as effect-allele dosages at the "
        "score's variants, read through the Ensembl REST API's genotype endpoint: the browser payload "
        "serves 30 of the 2,504 individuals, and five more tracked files hold slices for CI and the "
        "retired scores; DATA_LICENSES.md section 4 lists each file and its genotype-cell count. The "
        "2,504-individual matrices stay local and are not committed."
    ),
    attribution=(
        "The 1000 Genomes Project Consortium, 'A global reference for human genetic variation', "
        "Nature 526:68-74 (2015), doi:10.1038/nature15393."
    ),
)
DS_OPSSAT_AD = DatasetSpec(
    name="OPS-SAT-AD",
    licence="CC-BY-4.0",
    # The VERSION DOI of record 12588359 (v1), the files `datasets.OPSSAT_FETCH` downloads. The concept
    # DOI 10.5281/zenodo.12588358 now resolves to v2 (record 15108715), whose files differ and which
    # adds notebooks and a LICENSE file, so citing it named data this project does not use (Round 84).
    url="https://doi.org/10.5281/zenodo.12588359",
    licence_checked="2026-10-31",
    publishable=True,
    notes=(
        "2,123 annotated telemetry segments across 9 channels from ESA's OPS-SAT CubeSat, 20.4% "
        "anomalous, with 18 published per-segment features plus a `sampling` metadata column, and the benchmark's own train/test "
        "split. That split is stratified random, not temporal, so scores on it do not measure "
        "generalisation over time. Ruszczak et al., Scientific Data 12 (2025). CC BY 4.0, which "
        "permits redistributing the data with credit; the per-segment feature table is about "
        "507 KB, the raw segment file much larger. A different task "
        "from ESA-ADB: segment classification, not forecasting, so its score is not comparable "
        "with the Telemanom model's and neither is the other's baseline. Pinned to version 1 "
        "(Zenodo record 12588359), the files this project downloads; version 2 (record 15108715) "
        "changes the files and adds a LICENSE file."
    ),
    # Its DATA is redistributed here -- the whole published test partition ships inside two HF repos
    # as eval_sample.json -- so the CC BY credit is a condition on this project's own distribution,
    # not only a courtesy to a reader. It is not the only such corpus: WDBC, PaySim, AMLworld,
    # ESA-ADB, 5G-NIDD, BreastMNIST and gnomAD rows ship too.
    # The article AND the dataset record (RD18, Round 86). CC BY 4.0 asks for the creators "in the manner requested",
    # and the Zenodo record names its four in this order (read at source 2026-10-30). The record was appended by two
    # payload builders and missing here, so the cards and evaluation samples credited the article alone.
    attribution=(
        "Ruszczak, Kotowski, Evans & Nalepa, 'The OPS-SAT benchmark for detecting anomalies in "
        "satellite telemetry', Scientific Data 12, 710 (2025), doi:10.1038/s41597-025-05035-3, "
        "CC BY 4.0. Data: Ruszczak, B., Kotowski, K., Nalepa, J. & Evans, D., 'OPSSAT-AD - anomaly "
        "detection dataset for satellite telemetry', Zenodo (2024), doi:10.5281/zenodo.12588359 "
        "(version 1)."
    ),
)
DS_ESA_ADB = DatasetSpec(
    name="ESA Anomaly Dataset (ESA-ADB), Mission1 lightweight channels 41-46",
    licence="CC-BY-3.0-IGO",
    url="https://zenodo.org/records/12528696",
    licence_checked="2026-08-03",
    publishable=True,
    # CC BY 3.0 IGO REQUIRES ATTRIBUTION, and this field was empty until Round 51 while two models
    # trained against this corpus were published. Round 49 added `attribution` and backfilled "all
    # four CC BY corpora" - it matched on the string `CC-BY-4.0` and this licence is `CC-BY-3.0-IGO`,
    # so the one corpus whose licence is spelled differently is the one the backfill missed. Eighth
    # instance of a fix reaching every site but one.
    #
    # Kotowski first for the PAPER, De Canio first on the Zenodo RECORD - both correct, and
    # `references/REFERENCES.md` records why citing the paper for the benchmark and the Zenodo DOI for
    # the data is not an inconsistency. Thirteen places in this repository once credited OPS-SAT-AD to
    # "Kotowski et al."; the DOI and the Zenodo id are the reliable discriminators, not the surname.
    # The benchmark README asks for the DMLR journal version to be cited; the Zenodo record names
    # its own three creators, in this order.
    attribution=(
        "Kotowski et al., 'European Space Agency Dataset and Benchmark for Real-World Anomaly "
        "Detection in Spacecraft Time Series', Journal of Data-centric Machine Learning Research "
        "(DMLR), 2026 (earlier version: arXiv:2406.17826). Data: De Canio, Kotowski & Haskamp, "
        "'ESA Anomaly Dataset', Zenodo record 12528696 (2024), CC BY 3.0 IGO."
    ),
    notes=(
        # THE SPAN IS SOURCED. Table 1 of arXiv:2406.17826v2 gives the anonymised durations:
        # Mission1 14 years, Mission2 3.5, both 17.5 - so the 17.5 once carried here was the two
        # missions' total, not Mission1's. `scripts/publish_hf.py` copies `DatasetSpec.notes`
        # verbatim into the model card, so this sentence reaches the Hub.
        "Missions are anonymised Mission1/2/3 - they are not named Sentinel anything. "
        "Mission1 holds 14 years of telemetry and Mission2 3.5 (anonymised durations, "
        "arXiv:2406.17826v2 Table 1; the paper sizes the corpus by data points instead, because "
        "sampling rates vary and the timeline is anonymised). "
        "1.19% of points annotated across Mission1 and Mission2 (1.80% in Mission1). "
        "Mission3 is excluded upstream for triviality. This project's data is version 1.0 of the Zenodo record "
        "(12528696, 25 June 2024), which the benchmark's README links: its ESA-Mission1.zip matches that "
        "record's MD5. A version 2 (record 15237121, 17 April 2025, the same licence) has since replaced all "
        "three archives with files of other checksums, and neither it nor the README says what changed. "
        "The CC BY 3.0 IGO term "
        "appears on the Zenodo landing page but NOT in its REST metadata, which returns no licence "
        "at all - an API-only check reads this corpus as unlicensed."
    ),
)
#: THE RECORD OF WHY THIS CORPUS IS NOT SHIPPED, and nothing more: no model spec carries it, no loader
#: reads it, and since Round 84 no file of it is in the tree. The browser's anomaly demo and the full
#: deployment's CKKS stage score OPS-SAT-AD segments instead (`DS_OPSSAT_AD`,
#: `qsh.data.loaders.load_opssat_segments`).
DS_SMAP_MSL = DatasetSpec(
    name="NASA SMAP/MSL spacecraft telemetry (Telemanom)",
    licence="no licence granted for the data",
    url="https://github.com/khundman/telemanom",
    licence_checked="2026-10-30",
    # Nothing derived from data that carries no licence may be published, and nothing here is: no
    # published model trains on this corpus, and its bundled sample is gone.
    publishable=False,
    notes=(
        "NO SOURCE GRANTS A LICENCE FOR THIS DATA. The Telemanom repository's LICENSE.txt reads "
        "'Copyright (c) 2018, California Institute of Technology' and grants BSD-style terms for "
        "its software; it says nothing about the data. Nor is the data shown to be a US "
        "Government work: 17 U.S.C. 105 covers works prepared by federal officers or employees, "
        "and JPL is a NASA centre operated by Caltech. "
        "Not shipped and not loaded: the bundled sample (data/satellite/smap_msl_telemetry.tsv) and "
        "its browser copy were removed in Round 84, and the satellite demo scores OPS-SAT-AD (CC BY "
        "4.0) instead. ESA-ADB is the model dataset: SMAP/MSL is evaluated almost universally with "
        "point-adjusted F1, which TSB-AD (NeurIPS 2024) shows a uniform random score can beat."
    ),
)
DS_CICIDS2017_FIXED = DatasetSpec(
    name="CIC-IDS2017, Engelen-corrected redistribution (WTMC 2021)",
    licence="provider's own pages state conflicting terms",
    url="https://www.unb.ca/cic/datasets/ids-2017.html",
    licence_checked="2026-08-05",
    publishable=False,
    notes=(
        "Re-checked 2026-08-05, and the earlier wording here was too strong. Terms ARE stated, they "
        "just disagree: the Canadian Institute for Cybersecurity's institute-level FAQ says 'You may "
        "redistribute, republish, and mirror our datasets in any form; however, any use or "
        "redistribution of the data must include a citation', and places that under commercial use, "
        "while the CICIDS2017 dataset page itself says only 'publicly available for researchers' and "
        "names no licence. That is an unresolved ambiguity rather than a permission - the same class "
        "of question Round 19 settled by dropping the ImageNet dependency instead of guessing. The "
        "Engelen redistribution is separately hosted and states nothing. 5G-NIDD was evaluated as "
        "an alternative and rejected here on the same grounds, and THAT REJECTION IS WITHDRAWN: it "
        "is CC BY 4.0 with access_type Open at the authors' repository of record (Fairdata/Metax, "
        "DOI 10.23729/e80ac9df-d9fb-47e7-8d0d-01384a415361), and the subscription-required IEEE "
        "DataPort listing the rejection rested on is a mirror, not the source. CC BY 4.0 requires "
        "attribution wherever the data or a model trained on it is published; see DATA_LICENSES.md "
        "section 1, which is the owner of that adjudication - this note is a copy of it and copies "
        "are what went stale. 5G-NIDD does not change this spec either way: it is network-layer "
        "flow statistics, a different problem from QKD-attack classification, so the shipped "
        "telecom model still trains on synthetic telemetry and no code path loads this corpus."
    ),
)
DS_WDBC = DatasetSpec(
    name="Wisconsin Diagnostic Breast Cancer (UCI / sklearn)",
    licence="CC-BY-4.0",
    url="https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic",
    licence_checked="2026-08-03",
    publishable=True,
    notes=(
        "UCI relicensed its repository to CC BY 4.0; the dataset page states it explicitly. Ships in "
        "scikit-learn, which is why it is the bundled medical sample. Attribution is still required — "
        "'public domain' would be wrong."
    ),
    # The note directly above has said "attribution is still required" since Round 21 while there
    # was no field to put it in, so the requirement was recorded and not discharged. This is it.
    attribution=(
        "Wolberg, Mangasarian, Street & Street, 'Breast Cancer Wisconsin (Diagnostic)', UCI "
        "Machine Learning Repository (1993), doi:10.24432/C5DW2B, CC BY 4.0."
    ),
)

# The corpus this project rejected on licence grounds and then un-rejected: see DS_CICIDS2017_FIXED,
# which owns that retraction. Adopted here as its own model rather than as a replacement for the
# QKD-attack classifier, because it is a different problem.
DS_5G_NIDD = DatasetSpec(
    name="5G-NIDD (BTS1_BTS2_fields_preserved.csv)",
    licence="CC-BY-4.0",
    url="https://doi.org/10.23729/e80ac9df-d9fb-47e7-8d0d-01384a415361",
    licence_checked="2026-08-16",
    publishable=True,
    notes=(
        "1,215,890 real 5G network flows x 113 columns, counted in this file rather than quoted, "
        "9 classes: Benign 477,737 | UDPFlood 457,340 | HTTPFlood 140,812 | SlowrateDoS 73,124 | "
        "TCPConnectScan 20,052 | SYNScan 20,043 | UDPScan 15,906 | SYNFlood 9,721 | ICMPFlood 1,155. "
        "281,529 OF THOSE ROWS ARE THE SAME FLOWS AS 281,529 OTHERS UNDER A CONTRADICTORY LABEL, AND "
        "THE MODEL DOES NOT READ THEM. One attacker's UDP flood (10.155.15.7 to the victim) is in the "
        "first base station's file labelled Benign and in the second's labelled UDPFlood. The copies "
        "agree on every column but the labels and the file-position columns, and the 421,471 packets "
        "behind them carry identical timestamps in the two capture files. The loader removes the "
        "Benign copy, leaving 934,361 rows, Benign 196,208 of them, and asserts the count. "
        "LICENCE VERIFIED AT THE SOURCE, not at a mirror: the Metax record for dataset "
        "9d13ef28-2ca7-44b0-9950-225359afac65 reads access_type Open, license CC-BY-4.0 and "
        "restriction_grounds []. The IEEE DataPort listing whose subscription wall this project "
        "originally read as a licence restriction is a MIRROR; the Fairdata record is the "
        "authors' repository of record. "
        "ONE COLUMN MATTERS MORE THAN THE REST. This is "
        "`BTS1_BTS2_fields_preserved.csv`, 113 columns. The release also ships `Combined.csv` at 52 "
        "columns, which is what this project trained on until 17 August 2026. Same rows, same classes, "
        "same distribution - and all 52 of Combined's columns are informationally identical in the "
        "wide file, equal distinct-value counts on every one, so Combined is a strict column "
        "SUBSET. It omits `IdleTime`, a column worth 22 accuracy points on the rows as published "
        "(0.9829 with it, 0.7616 without) because it names the attack session's file, and so tells "
        "the two copies of the flood apart: its 17 values are all multiples of 128, "
        "one per session and base station, and read as Unix times they fall between 13 and 15 "
        "September 2022, though the dataset paper gives the captures as 26 and 29 August. It is "
        "dropped, as `StartTime` is. Five other columns Combined lacks (`Dir`, `Flgs`, `TcpOpt`, "
        "`sVlan`, `dVlan`) are worth 0.0006 accuracy between them - which is redundancy rather than "
        "emptiness, since `Dir` alone separates ICMPFlood at one-vs-rest AUC 0.9811 and `TcpOpt` "
        "separates SlowrateDoS at 0.9433 on the rows as published (0.9742 and 0.9246 on the rows the models now "
        "use). The other 41 columns already carry what they carry. "
        "SIXTY-SEVEN OF THE 113 COLUMNS ARE UNUSABLE and the loader drops them with reasons attached "
        "(qsh.models.datasets.NIDD_DROPPED, republished in the model's feature_spec.json): 3 labels "
        "(`Attack Type`, its binary collapse `Label`, and `Attack Tool` which scores accuracy 0.9615 "
        "on its own), 9 row identifiers, 10 host fingerprints (addresses, MACs, ports, IP ids), 5 "
        "columns bit-identical to `Dur` on every row (`RunTime`/`Mean`/`Sum`/`Min`/`Max`), the "
        "file label `IdleTime`, and 39 that hold exactly one state. 46 features remain. "
        "THE 39 SINGLE-STATE COLUMNS ARE WORTH A SEPARATE SENTENCE because their names promise "
        "signal: 30 of them are 100% NULL in this release, and that includes every SIntPkt/DIntPkt "
        "inter-packet-time column and every jitter column. They are empty, not weak. "
        "THE ROW IDENTIFIERS AND THE COPIES ARE ONE FINDING. On the rows as published, inputs equal "
        "on the two copies cannot pass accuracy 0.7685, so a higher score rests on a column that "
        "differs between them: `Unnamed: 0`, `Rank`, `Seq`, `Offset` or `IdleTime`. The dataset "
        "paper's 9-class baselines (Samarakoon et al., arXiv:2212.01298) rank `Seq` and `Offset` "
        "among their top-10 inputs, and Wang, Fok & Thing's 28 inputs include `Offset`. What that "
        "means for the published 5G-NIDD figures is under \"Published baselines this is measured against\" on the "
        "5G-NIDD classifier's card (telecom_ids.nidd)."
    ),
    # Taken VERBATIM from the Metax record's own `bibliographic_citation`, not assembled here. An
    # assembled credit line is a place to guess an author list; the depositors published the form
    # they want to be cited in, and using it is both safer and more correct.
    attribution=(
        "Y. Siriwardhana et al., 'Descriptor: 5G Wireless Network Intrusion Detection Dataset "
        "(5G-NIDD)', in IEEE Data Descriptions, doi:10.1109/IEEEDATA.2025.3592888. Dataset: "
        "doi:10.23729/e80ac9df-d9fb-47e7-8d0d-01384a415361, CC BY 4.0."
    ),
)

#: Provenance for the four samples bundled into the public demo and printed in its run log.
#:
#: These are NOT the training corpora — finance trains on AMLworld but the browser ships PaySim, and
#: conflating the two is exactly the mistake the "(bundled demo sample)" prefix exists to prevent.
#:
#: This is the single source of truth. It reaches the browser through ``frontend_config()`` ->
#: ``config.defaults.json`` (CI-parity-checked), the shipped JSON files through
#: ``scripts/prep_real_kaggle_data.py``, and is asserted against those JSON files by
#: ``tests/test_demo_provenance.py``. Three separate copies of these strings previously drifted apart
#: and shipped a licence claim the project had already published a correction for; one authority plus
#: a test is the fix.
BUNDLED_DEMO_SAMPLES: dict[str, tuple[str, DatasetSpec]] = {
    "finance_aml": (
        # The source is the credit's ("Data: Kaggle ealaxi/paysim1."), which the same log line prints after this (the
        # content review of the other pages, 2026-12-05, read it twice).
        "PaySim SIMULATOR output — synthetic transactions from aggregated real mobile-money logs "
        "(CC-BY-SA-4.0). ShareAlike applies to these bundled rows.",
        DS_PAYSIM,
    ),
    "medical_fl": (
        "real Wisconsin breast-cancer diagnostic measurements (UCI / scikit-learn, CC-BY-4.0)",
        DS_WDBC,
    ),
    "genomics": (
        "real 1000 Genomes phase-3 genotypes (no licence instrument: open-consent data, per IGSR's "
        "disclaimer; The 1000 Genomes Project Consortium, Nature 526:68-74, 2015) + the published "
        "PGS000783 effect weights (PGS Catalog; Kachuri et al., Nat Commun 11:6084, 2020, CC BY 3.0 IGO). "
        # The 158 of 162 are in the credit's "Changes:", which the same log line prints (the genomics content review of
        # 2026-12-05 read them twice in one line).
        "30 of 2,504 individuals ship in the browser payload - DATA_LICENSES "
        "section 4 justifies a slice of that size, not the full matrix.",
        DS_PGS_CATALOG,
    ),
    # OPS-SAT-AD since Round 84. The SMAP/MSL windows the page scored before have no data licence
    # from any provider (DS_SMAP_MSL), so the browser stopped serving them, and the TSV the Python
    # deployment read is gone too: its CKKS stage scores the same payload, from a byte-identical copy
    # under data/satellite/. The string is
    # `SATELLITE_PROVENANCE` in scripts/data/build_heldout_payloads.py, which writes the file.
    "satellite_comms": (
        "real OPS-SAT-AD telemetry segments (ESA OPS-SAT CubeSat; Zenodo 10.5281/zenodo.12588359, version 1, "
        "CC-BY-4.0): 18 precomputed per-segment features plus each segment's sampling rate, from the "
        "benchmark's test partition. The demo's "
        "anomaly regression is fitted offline on 370 of those 529 segments and the verdict is drawn from "
        "the other 159; it is not the published OPS-SAT detector.",
        DS_OPSSAT_AD,
    ),
}

#: Where each bundled sample is served from, so the parity test can find the file it must match.
DEMO_SAMPLE_FILES: dict[str, str] = {
    "finance_aml": "web/public/data/finance/paysim_sample.json",
    "medical_fl": "web/public/data/medical/breast_cancer_sample.json",
    "genomics": "web/public/data/genomics/pgs000783_breast_cancer.json",
    "satellite_comms": "web/public/data/satellite/opssat_segments.json",
}

#: The repository's own licence, Apache-2.0, granted for the rows its generator writes and for the
#: weights fitted on them (Round 84, the owner's choice). Until then this field said "no licence
#: granted", which was true: "generated by this repository" says where rows come from, not what
#: anyone may do with them, and that phrase had once stood here as if it were a grant. The bare
#: identifier lets the Hub card name it as `license: apache-2.0`.
DS_QKD_ATTACK_SYNTH = DatasetSpec(
    name="QKD attack telemetry (synthetic, signatures of this project's own design)",
    licence="Apache-2.0",
    url="https://arxiv.org/abs/2509.14282",
    licence_checked="2026-11-01",
    publishable=True,
    notes=(
        "8 classes = 7 attack types + normal, per Al-Kuwari et al. (IET Quantum Communication 7(1), "
        "e70028, 2026). The class list follows the paper; the 7 features and their signature "
        "values are this project's own design: illustrative, not fitted to any measurement. "
        "No public real QKD-attack capture was found (arXiv:2508.12749 reports anomalies recorded "
        "on an experimental QKD receiver and states no data release); this is labelled synthetic "
        "everywhere it is reported. The rows are written by this "
        "repository's generator (qsh.qml_ids.attacks), and they and the weights trained on them are "
        "released under the repository's licence, Apache-2.0."
    ),
)


# --------------------------------------------------------------------------- #
#  Metrics — the published numbers each model is measured against
# --------------------------------------------------------------------------- #
M_AML = MetricSpec(
    name="minority_class_f1",
    display="minority-class F1 (laundering)",
    baseline=0.6323,
    # The protocol differs from this project's, and the sentence says so because the comparison
    # caveat field is not set for this metric (setting it changes how the chart renders).
    baseline_source=(
        "GFP+XGBoost, IBM AMLworld HI-Small, NeurIPS 2023 D&B (63.23 +/- 0.17). Same metric and "
        "corpus, different protocol: that figure uses a 60/20/20 split by transaction order and "
        "IBM's Graph Feature Preprocessor updated over the test window in batches of 128 "
        "transactions, where the GFP paper reports 64.77 +/- 0.47 at the batches of 2,048 this "
        "project's features use (Blanusa et al., arXiv:2402.08593, Table 4); this project tests on the "
        "last 30 percent of transactions (fit 56, validation 14) with its own graph features, "
        "whose structural block is fitted on the training window."),
    # The best published number, which is what `ceiling` means. Since 2026-12-04 (the owner's choice of that day) it is
    # ExSTraQt's, read in its arXiv HTML that day (arXiv:2604.02899v1, 2026-04-03, whose page then stated no venue). It is
    # a peer-reviewed paper: Tariq and Hassani, ACM SAC '26, pp. 522-530, doi:10.1145/3748522.3779790, published
    # 2026-06-09 under CC BY 4.0 (Crossref and ACM's page, read 2026-12-18; arXiv now carries that DOI). The figures are the
    # arXiv version's, and the published version's Table 2, read in ACM's PDF reader on 2026-12-20 (the owner's choice of
    # 2026-12-19), gives the same two rows (78.90 +/- 0.23 under GFP's split, 80.89 +/- 0.32 under FraudGT's), its features
    # generated in batch (offline) mode only, the 128- and 2,048-transaction batches excluded. Table 2
    # gives a minority-class F1 of 78.90 +/- 0.23 on HI-Small under GFP's split and 80.89 +/- 0.32 under FraudGT's,
    # over five seeds, with features generated in batch (offline) mode. Before it the ceiling was TCEE's (arXiv:2610.29667v1,
    # ACM ICAIF '26, the owner's choice of 2026-11-29), 77.88 +/- 1.34 on its own 64/19/17 split, and before that MEGA
    # v3's (TMLR 08/2026) Multi-FraudGT at 75.81 +/- 0.75. The protocols differ from each other and from this project's.
    ceiling=0.789,
    ceiling_source=(
        "ExSTraQt, Table 2 of 'Extracting Money Laundering Transactions from Quasi-Temporal Graph Representation' "
        "(Tariq and Hassani, ACM SAC '26, doi:10.1145/3748522.3779790), as read in arXiv:2604.02899v1 (2026-04-03): "
        "78.90 +/- 0.23 on HI-Small under GFP's split "
        "(60/20/20 by transaction time) over five seeds, and 80.89 +/- 0.32 under "
        "FraudGT's, with its features generated in batch (offline) mode over the data. The ceiling since 2026-12-04. "
        "The previous ceiling, TCEE-PNA with Pair-PNA and Nbr-Attn (Table 2 of Savvidi, Bilgi, Atasu and van Deursen, "
        "'Leveraging Time-Series Foundation Models for Financial Crime Detection', ACM ICAIF '26, arXiv:2610.29667v1), "
        "has 77.88 +/- 1.34 on its own 64/19/17 split with frozen Chronos-2 embeddings, where its Multi-GNN row scores "
        "49.28; before it, MEGA's Table 16 (TMLR 08/2026, arXiv:2412.00241v3) has Multi-FraudGT at 75.81 +/- 0.75 on Small "
        "HI. A different protocol from this project's in each case."),
    companion="auprc",
)
M_BREASTMNIST_R50 = MetricSpec(
    name="auc",
    display="AUC",
    baseline=0.857,
    baseline_source=("ResNet-50 @28px, MedMNIST v2, Yang et al., Scientific Data 10:41 (2023) "
                     "(AUC 0.857 / ACC 0.812). The benchmark table lists it BELOW ResNet-18 @28px "
                     "(0.901) on the same corpus: one figure per model, with no conclusion drawn "
                     "about depth. This model checks that ordering under a training regime that "
                     "differs from the table's (see the model's notes)."),
    ceiling=0.919,
    ceiling_source="Google AutoML Vision, best in MedMNIST v2 at 28 px (AUC 0.919)",
    companion="accuracy",
)
M_BREASTMNIST = MetricSpec(
    name="auc",
    display="AUC",
    baseline=0.901,
    baseline_source="ResNet-18 @28px, MedMNIST v2, Yang et al., Scientific Data 10:41 (2023) (AUC 0.901 / ACC 0.863)",
    ceiling=0.919,
    ceiling_source="Google AutoML Vision, MedMNIST v2 (AUC 0.919)",
    companion="accuracy",
)
#: ResNet-18's own copy (Round 86, the owner's choice): the published 0.901 is a multi-trial mean, the card's headline one run.
#: Kept off `M_BREASTMNIST`, which the student's metric copies, so the student's published card does not change.
M_BREASTMNIST_RESNET18 = replace(M_BREASTMNIST, baseline_source=(
    M_BREASTMNIST.baseline_source + ". That baseline is \"the mean value of at least 3 trials\" (Yang et al.); this "
    "card's 0.9147 is one run, at seed 42; over seven runs differing only in the seed, this one among them, the AUC averages 0.8761 +/- 0.0218 (0.8517 to 0.9147, as the model's record keeps them), and only this run reaches 0.901"))
#: The CKKS student against the same baseline (Round 86). The bars share the metric and the test split, not the input:
#: the chart said "Both bars are the same metric on the same axis" over a 14 x 14 single-convolution student and a
#: 28 x 28 ResNet-18. The card does not print this field, so the student's card is unchanged.
#: The teacher-guided encoder with its encrypted square head (Round 86, batch 19): same split and input size as the
#: baseline, but its pre-registration judges on the 104 test images without a near-duplicate.
M_BREASTMNIST_ENCODER_HEAD = replace(M_BREASTMNIST, comparison_caveat=(
    "Both bars are AUC on the official BreastMNIST test split at 28 x 28. This model's pre-registration judged it on the "
    "104 test images without a near-duplicate among the training and validation images (0.9091 over five seeds; the "
    "exported seed 0.9171), and the headline here is the exported seed on all 156. Its encoder was fitted to the "
    "teacher's features, so it is the teacher's representation in a smaller network, not an independent method."))
M_BREASTMNIST_STUDENT = replace(M_BREASTMNIST, comparison_caveat=(
    "Both bars are AUC on the official BreastMNIST test split, and that is where the agreement stops: this student "
    "reads 14 x 14 images, downsampled from the 28 x 28 the baseline's ResNet-18 reads, and it is a single-convolution "
    "CNN distilled for CKKS, not a ResNet. The gap is what the encrypted tier's size costs, not two methods compared "
    "on one input."))
#: The 3D nodule student's metric (Round 86, batch 4): no published figure is on this split, so none is a baseline.
M_LIDC_NODULE3D = MetricSpec(
    name="auc",
    display="AUC, malignant against benign nodules, on the 347 test nodules of 148 held-out patients",
    baseline=None,
    baseline_source=(
        "none on this split. NoduleMNIST3D's official-split test AUCs (MedMNIST v2, Yang et al., Scientific Data 10:41, "
        "2023: ResNet-18 3D 0.863, ResNet-50 3D 0.875, auto-sklearn 0.914) are cited for context and not compared: that "
        "split holds other nodules (1,633, split 7:1:2, at the patient level by the paper's rule for datasets without an "
        "official split) and labels by a malignancy level (1 and 2 against 4 and 5, 3 left out) without saying how the "
        "readers' ratings are combined, where this page takes their median"),
    companion="balanced_accuracy",
)
#: The chest X-ray model's metric (Round 86). The baseline was read in full (`references/chest-xray-fl-prior-work.md`).
M_CXR_EFFUSION = MetricSpec(
    name="auroc",
    display="AUROC, Effusion, official test split",
    baseline=0.7585,
    baseline_source=("Wang et al., ChestX-ray8, CVPR 2017 (arXiv:1705.02315 v5, Table 17): Effusion AUROC 0.7585 on the "
                     "published split, a ResNet-50 from ImageNet with only its last layers trained, for all 14 findings"),
    companion="auroc_ap",
    companion_note=("the AUROC on AP films alone, the view the model does worse on, shown beside the overall figure "
                    "because the test split holds a larger share of AP films than training did"),
    comparison_caveat=("Both bars are Effusion AUROC on ChestX-ray14's official test split, and there the agreement "
                       "stops: the published figure is a 14-finding ResNet-50 from ImageNet with its last layers trained, "
                       "this model a one-finding ResNet-18 from random initialisation, trained under FedAvg at 224 px."),
)
M_PRS = MetricSpec(
    name="auroc_eur",
    display="AUROC (European ancestry)",
    baseline=0.626,
    # Read at the PGS Catalog REST API on 2026-11-26 (/rest/performance/search?pgs_id=PGS000783: two records).
    # Until Round 86's batch 6 this was PGS000072's PPM002038, 0.637, a record evaluated on 162 of that score's 187
    # variants, PGS000783's variants.
    baseline_source=(
        "A citation and not a target: PGS Catalog PPM002070 gives PGS000783 an AUROC of 0.626 for a model fitted "
        "WITH COVARIATES, the fewer of its two records' sets: age, genotyping array and PCs 1-15. The record (no "
        "confidence interval recorded; C-index 0.62, SE 0.005) is incident breast cancer in n=216,273 "
        "European-ancestry women in UK Biobank - 4,760 cases and 211,513 controls - from Kachuri et al., Nat "
        "Commun 11:6084 (2020), doi:10.1038/s41467-020-19600-4. Two reasons, both from the record itself: the "
        "model is fitted WITH COVARIATES, which a bare weighted dot product does not have, and it is an AUC at 5 "
        "years. The score's other record, PPM002054, adds family history of breast cancer, parity, age at "
        "menarche, body mass index, menopausal status, hormone replacement therapy, oral contraceptive use, "
        "alcohol intake and body mass index by menopausal status, and reports an AUROC of 0.637 and a hazard "
        "ratio of 1.52 (95% CI 1.47-1.56) on the same cohort. PGS000072's record PPM002038, from the same article "
        "and cohort, carries the same two figures for 'only 162 of the original 187 SNPs', the variants of "
        "PGS000783; the records do not say whether they are one evaluation filed twice."
    ),
    ceiling=0.637,
    ceiling_source=(
        "The higher AUROC of PGS000783's two Catalog performance records: PPM002054, 0.637, with the risk-factor "
        "covariates the baseline source lists (read 2026-11-26). Both are in European-ancestry women in UK "
        "Biobank, so the Catalog holds no figure for this score in any other ancestry: the ancestry gap this page "
        "shows is measured from genotypes, not read from a published AUROC. Outside the Catalog, Chen et al. (J Epidemiol "
        "Glob Health, 2026-09-25, doi:10.1007/s44197-026-00647-3) report an AUROC of 0.526 (95% CI 0.514-0.539) for it "
        "among 12,480 subjects at a Taiwanese hospital with 44 of its 162 SNPs included, among the scores that did not "
        "separate cases from controls significantly (read 2026-12-04); with a quarter of its variants, that is not this "
        "score's figure in an East Asian population."
    ),
    companion="",
    # Any germline-SNP PRS claiming much above ~0.70 discrimination is measuring something else.
)
M_OPSSAT = MetricSpec(
    name="auc_pr",
    display="AUC PR",
    baseline=0.979,
    baseline_source=("FCNN, best of the 30 algorithms benchmarked in Ruszczak et al., Scientific "
                     "Data 12 (2025), on this dataset's own test split (AUC PR 0.979, F1 0.946, "
                     "MCC 0.932). XGBOD reaches 0.975 and RF+ICCS 0.963."),
    ceiling=0.979,
    # "there is no higher number to cite" until Round 86: that holds of AUC PR, the only metric this field is read
    # against, and was read as a claim about every metric.
    ceiling_source=("FCNN, the best AUC PR among the 30 baselines Ruszczak et al. benchmarked on this split; "
                    "no higher published AUC PR was found."),
    # Area under the precision-recall curve is the headline because the positive class is 20.4% of
    # the data: accuracy would read ~0.80 for a detector that never fires at all.
    companion="f1",
)
M_ESA = MetricSpec(
    # ESA-ADB's own metric since Round 86, the one its 0.968 is: event precision multiplied by the time-level true-negative
    # rate. Until then the headline was `event_wise_f0_5`, the uncorrected score, read against this corrected baseline.
    name="corrected_event_wise_f0_5",
    display="corrected event-wise F0.5 (ESA-ADB)",
    baseline=0.968,
    baseline_source=(
        "ESA-ADB Supplementary Table 9 (arXiv:2406.17826 v2; Table 18 of the DMLR 2026 version, read 2026-11-07), "
        "Mission1 lightweight (ch. 41-46), Telemanom-ESA-Pruned: corrected event-wise F0.5 0.968 (precision 0.999, "
        "recall 0.862) for ANOMALIES ALONE, which is what this project scores, so it is the like-for-like row. Earlier "
        "versions of this note cited Table 2's 0.786 (Table 4 of the DMLR version), which scores all events but communication gaps, anomalies PLUS annotated rare "
        "nominal events: a real number, and the lenient row. The Telemanom forecaster is now trained, thresholded and "
        "scored by ESA-ADB's own recipe and rules (scripts/train/satellite_telemanom.py): its Mission1 split, the 30 s "
        "zero-order hold, its scaling and training windows, Telemanom's thresholding as ESA-ADB's "
        "TelemanomThresholding applies it, and a reimplementation of its ESAScores over the test half's 29 anomalies. "
        "Two choices behind the published figure are not copied into this project's own result, and the record "
        "carries both: its floor of 0.05/7 was set by hand, by a manual analysis its DMLR version calls highly "
        "subjective and places on the training data's smoothed errors (page 51) or on the validation set's "
        "reconstruction errors (page 55; read 2026-12-04), so the floor here is chosen on the validation months by "
        "a stated rule; and ESA-ADB's prepared series reads the labels to write annotated "
        "samples the zero-order hold dropped back onto the grid. Applying both reproduces the published figure "
        "(esa_scores.restored_annotated_samples in the record)."
    ),
    ceiling=None,
    ceiling_source="",
    # The record's key, `published_full_channel_f0_5`. This named `event_wise_f0_5_full_channels`, which no record
    # carries, so the card announced a companion its own table did not contain (Round 86, a reader).
    companion="published_full_channel_f0_5",
    companion_note=("the same method's published score on the full Mission1 channel set (ESA-ADB Table 2, 0.061), "
                    "a figure from the paper and not measured here, beside its matched lightweight figure 0.786"),
    # The companion is the whole point: the same method scores 0.061 on the full Mission1 channel set -
    # but that is a TABLE 2 figure, whose matched lightweight partner is Table 2's 0.786, not the 0.968
    # three lines above (Supp. Table 9, anomalies alone, whose own full-channel number is 0.039). The
    # channel-scope collapse only means something within one table and one event set.
    # NO comparison caveat since Round 86. Until then the two bars shared a metric name and not a measurement: three
    # scored events here against ESA-ADB's 29, another split and resampling, and no time-level TNR factor. Now both are
    # ESA-ADB's corrected event-wise F0.5 over the same 29 anomalies by its own rules, so the chart's like-for-like
    # caption is true; the difference between the bars is the two choices `baseline_source` names, and the record's
    # esa_scores carries the arm that applies them and reproduces the published figure.
    comparison_caveat="",
)
M_IDS = MetricSpec(
    name="macro_f1",
    display="macro F1 across attack classes",
    baseline=None,
    baseline_source=(
        "No trustworthy single number: Engelen et al. (WTMC 2021 @ IEEE S&P Workshops) show aggregate "
        "accuracy sits at 0.99 both before and after correcting CIC-IDS2017 while Bot F1 moves "
        "0.60 -> 0.99 and Web Attack XSS F1 moves 0.18 -> 0.79 (Table II; the 0.11 quoted by an "
        "earlier revision of this note was XSS's ORIGINAL RECALL, not an F1). Per-class F1 is "
        "reported instead."
    ),
    companion="aggregate_accuracy",
)
M_QML_IDS = MetricSpec(
    name="macro_f1",
    display="macro F1 (synthetic QKD-attack telemetry)",
    baseline=None,
    baseline_source=(
        "Architecture showcase, not a performance claim. On THIS project's synthetic telemetry neither "
        "quantum model beats the classical random forest (binary attack-against-normal macro F1 on each quantum "
        "model's own split: a forest 0.990 against the variational QNN's 0.467, what predicting every row an attack "
        "scores, and 1.0 against the quantum-kernel SVC's 0.832). "
        "Published results are MIXED, not uniformly below a random forest -- an earlier revision of this "
        "note claimed they were, and the very paper cited here contradicts it: Al-Kuwari et al. "
        "(arXiv:2509.14282) Table VIII reports a hybrid QLSTM at 94.7% accuracy / 94.7% F1 against their "
        "own random-forest baseline on the same generated data, at 81.5 to 82.6% accuracy by tree count "
        "(read at the source, 2026-11-12). This project's forest reaches macro F1 0.987 on its own generator; "
        "the metrics and the simulations differ, so the figures rank nothing, but this generator's classes "
        "separate more easily than theirs. What remains well-founded is caution "
        "about evaluation quality rather than a universal ranking: arXiv:2512.05069 was withdrawn by "
        "its own authors, who 'have identified limitations in the experimental evaluation, which are "
        "insufficient to fully support the paper's conclusions' (its v2 comment, 2026-04-02). That "
        "single withdrawal is thin support for a field-wide claim, so the anchor is now a survey: "
        "Kaissar, Bou Nassif & Bouridane, Future Internet 18(5):234 (2026-04-27, CC BY 4.0, DOI "
        "10.3390/fi18050234), systematic to January 2026, finds that 'most current approaches rely on "
        "simulated quantum environments and legacy datasets, while evaluation practices remain "
        "inconsistent across studies' - active but methodologically early, which is a different and "
        "better-founded statement than 'worse than a random forest'. The Al-Kuwari paper is now "
        "peer-reviewed: IET Quantum Communication 7(1), DOI 10.1049/qtc2.70028 (2026-02-23). And the "
        "nearest 2026 results are CLASSICAL, which corroborates the framing here. The nearest in shape, "
        "read at the abstract on 2026-11-21 and in full on 2026-12-04: Isha et al. (arXiv:2608.04047, 2026-08-04, a "
        "preprint) classify seven BB84 eavesdropping attacks and a normal channel, eight classes like this model's but "
        "only three of the same attacks (intercept-resend, photon-number splitting and Trojan horse; theirs add beam "
        "splitting, time shift, quantum cloning and fake state), "
        "under noise and loss from 63 temporal QBER features, with XGBoost at macro F1 0.8803 over ten "
        "runs on their own simulator, where a fixed 11% QBER threshold reaches 25.82% accuracy as an "
        "attack-or-normal detector. Their simulator and features are not this project's, so the figures "
        "rank nothing either. IACR ePrint 2026/1282 reaches 96.9% recall / 97.6% precision with "
        "physics-aware temporal features plus XGBoost against 17.3% for static QBER thresholding, but "
        "on a DIFFERENT problem: entanglement-based BBM92, binary detection of blended sub-threshold "
        "attacks on simulated FSO telemetry. And a synthetic score need not travel: QF-LOG "
        "(arXiv:2610.25203, QUANCOM 2026) reports macro F1 0.82 on its generator and 0.56 on the same "
        "equations under shifted operating parameters. Each is an anchor, not a baseline."
    ),
    companion="classical_rf_macro_f1",
)
#: The published `telecom_ids.qml` artefact IS the random forest, so its headline is the forest's macro F1, which the
#: record keeps as `classical_rf_macro_f1`. Under `M_QML_IDS` it declared `macro_f1`, which that record does not carry,
#: so neither its card nor the use-case card showed a headline (Round 86, a reader). Its students keep `M_QML_IDS`.
M_QML_IDS_PUBLISHED_RF = replace(M_QML_IDS, name="classical_rf_macro_f1", companion="aggregate_accuracy")
M_NIDD = MetricSpec(
    name="macro_f1",
    display="macro F1 across 9 network-attack classes",
    # `baseline=None` IS THE DECISION, and it follows M_IDS above rather than being an omission.
    # `ModelPanel` renders `metric.baseline` beside whichever recorded key matches `metric.name`, so
    # `baseline=0.9961` here would print "macro_f1 0.9266, baseline 0.9961" - a macro F1 against an
    # ACCURACY, which is the exact failure tests/test_metric_baseline_consistency.py exists for. The
    # published figures for this corpus are accuracies; they belong in prose, below.
    baseline=None,
    baseline_source=(
        "Two published figures on 5G-NIDD are usually quoted - Wang, Fok & Thing report 99.61% "
        "accuracy for a classical CNN and 99.71% for a hybrid quantum-classical Quan-ConvCNN - and "
        "BOTH are accuracies on the BINARY benign-versus-malicious task, while this model is scored "
        "on 9 classes, which is why the row shows no published number. The 9-class anchors are the "
        "dataset paper's random forest at 99.48% accuracy on its top-10 features (Samarakoon et "
        "al., arXiv:2212.01298) and BiTAD (Future Internet 17(11):482) at 90.47% accuracy on the multiclass task. Caveats. (1) The Wang, Fok & Thing authors' own claim is about "
        "generalisation to UNSEEN attacks rather than about the headline; "
        "`references/REFERENCES.md` WS2 records this. (2) THOSE FIGURES ARE ON THE ROWS AS PUBLISHED, "
        "WHERE ONE ATTACKER'S FLOOD IS PRESENT TWICE UNDER CONTRADICTORY LABELS, and this model's are "
        "on the 934,361 rows left when the Benign copy is removed. (3) MEASURED HERE, on the rows as "
        "published, with an identical gradient-boosted model: accuracy 0.7616 with every identifier, "
        "every host fingerprint and the file label dropped, and no model reading those columns can "
        "pass 0.7685; 0.9829 with the file-label column `IdleTime` restored. On the cleaned rows it "
        "reaches 0.9979 without them. (4) A score above 0.7685 on the rows as published rests on a "
        "column that differs between the two copies, and those are the file-position columns: "
        "the dataset paper's top-10 inputs include `Seq` and `Offset`, and of Wang, Fok & Thing's 28 "
        "inputs exactly one, `Offset`, differs. Fitted to those 28, this project's booster scores "
        "binary accuracy 0.9599 with `Offset` and 0.7643 without it; that is not a rerun of their "
        "network. (5) When Wang, Fok & Thing train on one base station and test on the other, their "
        "accuracies fall from above 98% to 78.2-78.9% trained on base station 1 and 57.2-81.6% trained "
        "on base station 2 (their Tables V and VI), where the classical CNN, at 74.28%, beats four of "
        "the five hybrids. With the copies in place this project's booster falls the same way, to "
        "0.4199 and 0.6059, and with them out it scores 0.9973 and 0.9877. These figures are an "
        "anchor and not a target that has been beaten or missed."
    ),
    companion="aggregate_accuracy",
)

#: The 5G-NIDD federation's metric (Round 86, batch 6). Its comparison is this project's own pre-registered one, not a
#: published figure, so `baseline` is None as for M_NIDD and the numbers are in `baseline_source`.
M_NIDD_FED = MetricSpec(
    name="flamby_macro_f1",
    display="macro F1 across 9 network-attack classes, the mean of the two base stations' test flows (FLamby's metric)",
    baseline=None,
    baseline_source=(
        "No published figure on this split: no peer-reviewed federation of 5G-NIDD by base station was found "
        "(2026-11-26). The comparison is the pre-registered one in references/telecom-nidd-federated-preregistration.md, "
        "on the same rows and by the same metric: station 1's own model 0.985, pooling every flow in one place (the "
        "5G-NIDD linear student, which the page ran under CKKS from 26 November 2026 until its square network replaced "
        "it on 28 November) 0.974, "
        "station 2's own model 0.959 (docs/measurements/telecom-nidd-federated-2026-11-26.json)."),
    companion="pooled_flamby_macro_f1",
    companion_note=("the same procedure on every flow in one place, the 5G-NIDD linear student, scored by the same "
                    "metric"),
)


# --------------------------------------------------------------------------- #
#  The registry
# --------------------------------------------------------------------------- #
_ONNX_PAIR = (
    # fp32 serves BOTH: it is the server tier's graph, and it is also the browser's fallback when
    # the int8 build uses operators ORT Web cannot execute (dynamic quantisation alongside LSTM).
    # Marking it server-only left the browser with no runnable artefact and no way to say why.
    ArtifactSpec("onnx/model.onnx", "onnx", "fp32", "both"),
    ArtifactSpec("onnx/model_int8.onnx", "onnx", "int8", "browser"),
    ArtifactSpec("model.safetensors", "safetensors", "fp32", "server"),
    ArtifactSpec("feature_spec.json", "json", "none", "both"),
)

#: The distilled students. A linear model of tens of parameters gains nothing from int8 and the
#: plain weights are worth shipping: at this size they are readable by eye, which is part of the
#: point of an encrypted tier you are asked to trust.
_STUDENT_ARTIFACTS = (
    ArtifactSpec("onnx/model.onnx", "onnx", "fp32", "both"),
    ArtifactSpec("weights.json", "json", "fp32", "both"),
)

#: medical_fl.student is a small convolutional net rather than a linear model. It carries a
#: safetensors checkpoint AND a structural weights.json: the browser evaluates this student under
#: CKKS, and it can extract neither conv kernels from safetensors nor from ONNX without a parser
#: this project does not ship. Without the JSON the encrypted convolution ran on the student's
#: shape with a synthetic kernel pattern -- a real homomorphic convolution, but not this model's
#: inference, so crypto_fidelity stayed a number measured offline and unverifiable in a browser.
_STUDENT_ARTIFACTS_TORCH = (
    ArtifactSpec("onnx/model.onnx", "onnx", "fp32", "both"),
    ArtifactSpec("weights.json", "json", "none", "browser"),
    ArtifactSpec("model.safetensors", "safetensors", "fp32", "server"),
)


#: For models where dynamic int8 quantisation has nothing to quantise. A tree ensemble keeps its
#: parameters in node attributes rather than weight tensors, so no int8 graph is produced and none is
#: uploaded -- declaring one anyway pointed the browser tier at a file that does not exist at the
#: pinned revision, which would 404 rather than degrade.
_ONNX_FP32_ONLY = (
    ArtifactSpec("onnx/model.onnx", "onnx", "fp32", "both"),
    ArtifactSpec("model.safetensors", "safetensors", "fp32", "server"),
    ArtifactSpec("feature_spec.json", "json", "none", "both"),
)

_SPECS: tuple[ModelSpec, ...] = (
    # ---------------- finance / AML ----------------
    ModelSpec(
        usecase="finance_aml",
        tier="t2_industry",
        key="finance_aml.gbm",
        label="Graph-feature gradient boosting",
        # NOT IBM's Graph Feature Preprocessor (GFP): that ships in `snapml` under a proprietary
        # licence and is excluded here. scripts/train/finance_aml.py reimplements graph features.
        architecture=("114 inputs computed by this project (not IBM's Graph Feature Preprocessor): per-account and "
                      "structural graph features, per-transaction window features and pair counts + XGBoost"),
        params=None,
        dataset=DS_AMLWORLD,
        metric=M_AML,
        artifacts=_ONNX_FP32_ONLY,   # tree ensemble: no int8 graph exists to serve
        hf_repo="qsh-finance-aml-gbm",
        eval_split=(
            "a draw from the held-out temporal test window, the last 30 percent of the "
            "transactions in time order, enriched to 2 percent laundering"),
        notes=("The browser-tier finance model: it scores one feature row per transaction with no "
               "message passing at scoring time. That row is not stateless - its per-account and "
               "structural features are computed from the account's earlier transactions - so a "
               "deployment needs that history to score a new transaction. It is not evaluated under "
               "encryption: since 2026-11-25 the public page encrypts its AMLworld square network, trained on the "
               "labels rather than distilled, on the 8,192 test-window rows of this model's sample and on one of them "
               "for its one-row CKKS step; until then it encrypted the CKKS-linear student distilled from this model "
               "(finance_aml.student) on "
               "those rows, and a four-feature PaySim surrogate for the one-row step."),
    ),
    ModelSpec(
        usecase="finance_aml",
        tier="t1_crypto",
        key="finance_aml.student",
        label="CKKS-linear fraud student",
        architecture="logistic regression distilled from the gradient-boosting teacher",
        params=None,
        dataset=DS_AMLWORLD,
        metric=M_AML,
        runs_encrypted=True,
        artifacts=_STUDENT_ARTIFACTS,
        hf_repo="qsh-finance-aml-ckks-student",
        eval_split=(
            "the rows of the gradient-boosting teacher's sample, a draw from the held-out temporal test window, "
            "the last 30 percent of the transactions in time order, enriched to 2 percent "
            "laundering"),
        # `runs_encrypted=True` is true of the MODEL, which CKKS evaluates as its card says. The public page encrypted it
        # from Round 84, when its private-inference figure moved to this student on held-out rows, until F7b
        # (2026-11-25), when F7b's square network replaced it on both of the page's encrypted paths.
        notes=("Encrypted on the public page until 2026-11-25: its private-inference figure "
               "scored this 115-parameter AMLworld student under CKKS on the 8,192 test-window rows of "
               "the gradient-boosting teacher's sample (256 ciphertexts, 32 rows each), against the same model in plaintext. Since "
               "then the two page paths that encrypted it run the AMLworld square network instead "
               "(references/finance-square-student-page-preregistration.md): the figure on those rows, and the one-row "
               "CKKS step, its MPC argmax, the reported class and the SHAP bars on one of them, where until then the "
               "four-feature linear model bundled with the PaySim sample ran (log amount, a TRANSFER or CASH_OUT flag, a "
               "night-hour flag and a first-seen-payee flag; no feature built from PaySim's balance columns). This "
               "student stays published, and the page re-scores it in plaintext with the other published models; the "
               "full deployment's finance pipeline encrypts its own PaySim-trained surrogate over those four. Its "
               "agreement with the teacher (`agreement`) is measured offline, at training time, in "
               "plaintext; each browser run measures `encrypted_agreement`, CKKS against plaintext "
               "for the model it encrypts."),
    ),
    # The medium and large encrypted tiers, trained (Round 86, audit item B19). After the student, because the browser takes
    # the first t1_crypto model as the use case's student.
    ModelSpec(
        usecase="finance_aml",
        tier="t1_crypto",
        key="finance_aml.mlp_large",
        label="MLP on per-transaction features, under CKKS and garbled circuits",
        architecture="MLP [114, 128, 64, 2], ReLU: 32 AMLworld inputs of the transaction's own attributes and its accounts' features "
                     "(11 of them per-account aggregates computed causally), 79 per-transaction window features and 3 pair features, "
                     "in batches of 2,048",
        params=None,
        dataset=DS_AMLWORLD,
        metric=M_AML,
        runs_encrypted=True,
        artifacts=_STUDENT_ARTIFACTS,
        hf_repo="qsh-finance-aml-mlp-large",
        eval_split=("the rows of the gradient-boosting teacher's sample, a draw from the held-out temporal test window, the last 30 percent of the "
                    "transactions in time order, enriched to 2 percent laundering, with the same 114 inputs"),
        notes=("A non-linear model the finance page runs under encryption beside its square network, the linear layers under CKKS and the ReLUs and argmax in garbled circuits. Trained on the fit window with class weights, "
               "distilled from IBM's Multi-PNA+EU run on the same windows, seed 1 with its BatchNorm statistics recomputed on the fit window (the target 0.7 times the label plus 0.3 times its probability, the weight chosen on validation); "
               "scaling and seed chosen on the validation window, every seed's figure in the record. Its features see transactions up to the end of their batch of 2,048, as the Graph Feature Preprocessor paper processes them. "
               "Its teacher's family is IBM's Multi-PNA+EU (finance_aml.gnn), trained here under IBM's protocol; the finance page's IBM Multi-GNN tab runs that model's best seed on validation and draws this MLP against it. "
               "Its record's teacher_agreement is agreement with the gradient-boosting teacher's decisions (finance_aml.gbm) at that model's threshold, not with Multi-PNA+EU."),
    ),
    ModelSpec(
        usecase="finance_aml",
        tier="t1_crypto",
        key="finance_aml.gnn_compact",
        label="Compact transaction GNN, under CKKS and garbled circuits",
        architecture=("Message passing on a fixed tree: 2 endpoints and 4 neighbour slots per direction at each, a shared per-slot map with no bias and a sum per direction, "
                      "a second layer per endpoint, beside the 114-feature MLP channel; 608 ReLUs"),
        params=None,
        dataset=DS_AMLWORLD,
        # A graph model's comparator (Round 86, the owner's choice): under M_AML its card named GFP+XGBoost's 63.23, the
        # gradient booster's baseline, which this file's own `finance_aml.gnn` card says does not belong to a GNN.
        metric=replace(M_AML, baseline=0.6816, baseline_source=(
            "Multi-PNA+EU on AML Small HI: 68.16 +/- 2.65 minority-class F1, five runs (Egressy et al., 'Provably Powerful "
            "Graph Neural Networks for Directed Multigraphs', AAAI 2024, arXiv:2306.11586, Table 2), the architecture this "
            "model is distilled from, run here from IBM's code on this project's windows over five seeds (finance_aml.gnn, "
            "scripts/train/ibm_multignn/). Different setting: this model reads a capped neighbourhood of 16 edges per "
            "transaction, where Multi-PNA+EU reads a sample of the whole test-window graph. GFP+XGBoost's 63.23 is the "
            "gradient booster's baseline, not a graph model's.")),
        runs_encrypted=True,
        artifacts=(ArtifactSpec("weights.json", "json", "fp32", "both"),),
        hf_repo="qsh-finance-aml-gnn-compact",
        eval_split=("the rows of the published MLP's fixtures, the held-out temporal test window, half of them laundering, each with its capped neighbourhood"),
        notes=("The finance page's graph model under encryption. Trained on the same windows as the published MLP, with the shape, learning rate, endpoint scaling and seed chosen on validation, "
               "and distilled from IBM's Multi-PNA+EU run on those windows, seed 1 with its BatchNorm statistics recomputed on the fit window (the target 0.7 times the label plus 0.3 times its probability, the weight chosen on validation; "
               "`scripts/train/ibm_multignn/` reproduces the teacher). Its neighbours and features see transactions up to the end of their batch of 2,048. It reads 16 edges per transaction, "
               "where the official Multi-GNN models read a sample of the whole graph IBM's loader builds for testing, every edge of the corpus, so the two are different settings. Its teacher's family is IBM's Multi-PNA+EU (finance_aml.gnn), which the finance page's IBM Multi-GNN tab runs and draws this model against."),
    ),
    # IBM's two models after the page's own (Round 86, 2026-11-18): the browser takes the first published model as the
    # pipeline's default (browserModels) and the first industry model with a record as the page's headline
    # (teacherModel), and both are the gradient-boosting teacher's, as before IBM's models were trained and published.
    ModelSpec(
        usecase="finance_aml",
        tier="t2_industry",
        key="finance_aml.gnn",
        label="IBM Multi-PNA+EU, IBM's protocol",
        architecture=("PNA with reverse message passing, multigraph port numbering, ego IDs and edge updates (IBM/Multi-GNN at "
                      "252b025, Apache-2.0), 2 layers of width 20"),
        params=64374,         # trainable, counted in the exported checkpoint; BatchNorm statistics and degree buffers excluded
        dataset=DS_AMLWORLD,
        # Its own published figure is its target (Round 86). GFP+XGBoost's 63.23 belongs to the gradient booster.
        metric=replace(M_AML, baseline=0.6816, baseline_source=(
            "Multi-PNA+EU itself on AML Small HI: 68.16 +/- 2.65 minority-class F1, five runs on the paper's own split "
            "(Egressy et al., 'Provably Powerful Graph Neural Networks for Directed Multigraphs', AAAI 2024, "
            "arXiv:2306.11586, Table 2). Run here from IBM's code on this project's windows over five seeds, each listed "
            "with the test F1 IBM's loop logs at its kept epoch, the paper's measure, beside the exported model's. "
            "GFP+XGBoost's 63.23 is the baseline of the gradient-boosting model this demo ships, not of this architecture.")),
        artifacts=(ArtifactSpec("onnx/model.onnx", "onnx", "fp32", "browser"),),
        # Published on the owner's approval of its card, 2026-11-18 (Round 86).
        hf_repo="qsh-finance-aml-gnn",
        eval_split=("16 held-out transfers of the temporal test window, the published MLP's fixtures, half of them laundering, "
                    "with the neighbourhood IBM's loader samples for them from the graph it builds for testing, every "
                    "edge of the corpus"),
        notes=(
            "IBM's official Multi-PNA+EU, trained here from IBM's code (IBM/Multi-GNN at 252b025, Apache-2.0, with "
            "scripts/train/ibm_multignn/project_split.patch for this project's windows) for IBM's 100 epochs, five seeds. "
            "The kept epoch is IBM's own rule and the exported seed is the one with the best logged validation F1. IBM's "
            "loop never calls model.eval(), so a checkpoint it saves carries BatchNorm statistics last set by the test "
            "pass; the exported one has them recomputed on the fit window (precise_bn.py), and its figures are scored in "
            "eval mode at the threshold tuned on validation. The page runs it "
            "in plaintext: onnxruntime-web scores its 16 held-out transfers with the neighbourhood IBM's loader sampled "
            "for them, and nothing of it runs under encryption. IBM's protocol samples neighbourhoods from a graph that, "
            "for testing, holds every edge of the corpus, so a transfer's neighbourhood can include later transfers, "
            "which the finance page's IBM Multi-GNN tab counts; its causal twin is the causal Multi-PNA+EU "
            "(finance_aml.gnn_causal). The compact GNN and the MLP are distilled from this model, seed 1. "
            "Message passing over the whole graph needs every account's neighbourhood at scoring time, which the "
            "browser holds here only for these 16 transfers. Bilgi et al. (arXiv:2610.18054v2, preprint) run an "
            "edge-centric GNN under CKKS on the IBM AML benchmark at 5.31 s per queried transaction (1.65 s amortized "
            "over a batch of 16) with HEonGPU on one RTX 5090, with the graph held in plaintext by the server - "
            "server-side evaluation only, since those figures exclude the client's encryption and decryption, key "
            "generation and network communication - and its encrypted predictions agree with those of the same network "
            "in plaintext, its ReLU replaced by a degree-5 polynomial, on 99.25% of 2,000 test seed edges. Nor is Multi-PNA the strongest published model on Egressy et al.'s split: the published version of MEGA (TMLR 08/2026) "
            "re-runs it at 67.35 +/- 2.89 on Small HI, below FraudGT, Multi-FraudGT and every "
            "MEGA variant in its table."
        ),
    ),
    ModelSpec(
        usecase="finance_aml",
        tier="t2_industry",
        key="finance_aml.gnn_causal",
        label="IBM Multi-PNA+EU, causal protocol",
        architecture=("PNA with reverse message passing, multigraph port numbering, ego IDs and edge updates (IBM/Multi-GNN at "
                      "252b025, Apache-2.0), 2 layers of width 20"),
        params=64374,         # the same network as finance_aml.gnn; only what it reads differs
        dataset=DS_AMLWORLD,
        metric=replace(M_AML, baseline=0.6816, baseline_source=(
            "Multi-PNA+EU on AML Small HI: 68.16 +/- 2.65 minority-class F1, five runs on the paper's own split (Egressy "
            "et al., AAAI 2024, arXiv:2306.11586, Table 2), under IBM's protocol. This model reads less than that protocol "
            "does, nothing past a transfer's horizon, so the figure is a reference for it rather than a like-for-like "
            "comparison.")),
        artifacts=(ArtifactSpec("onnx/model.onnx", "onnx", "fp32", "browser"),),
        hf_repo="qsh-finance-aml-gnn-causal",   # published on the owner's approval of its card, 2026-11-18
        eval_split=("16 held-out transfers of the temporal test window, the published MLP's fixtures, half of them laundering, "
                    "each with the neighbourhood the causal protocol samples: its batch of 2,048 or earlier transfers, a batch "
                    "split where it spans more than 17 minutes"),
        notes=(
            "IBM's Multi-PNA+EU under the causal protocol (scripts/train/ibm_multignn/causal.patch on top of the split "
            "patch): each mini-batch is one batch of 2,048 transfers in time order, split "
            "where it spans more than 17 minutes, sampled with IBM's shared sampler, with every sampled transfer later than "
            "that batch dropped, and every window scaled by the fit window's statistics. Scaled that way, IBM's absolute "
            "timestamp input lay outside every value training saw on the test window, so this model reads in its place "
            "each transfer's time before the end of its batch over the fit window's span, clipped to [-1, 0] "
            "(QSH_CAUSAL_TIME=lag); the input set to zero (drop) was trained the same "
            "way, and lag has the better mean logged validation F1 over five seeds each. Trained with early stopping after "
            "20 epochs without a better validation F1 and four loader processes; the kept epoch is IBM's rule and the "
            "exported seed the best logged validation F1 of lag's five. Nothing it reads lies past the horizon the page's "
            "own models give a transfer, the end of its batch of 2,048 and at most 17 minutes after it, and its BatchNorm "
            "statistics are recomputed on the fit window, so its normalisation does not read the test window either. The "
            "record also gives the same checkpoints' test F1 under the plain batches of 2,048, under which lag's input "
            "lies outside the range training saw for part of the test window, as the card states. It runs in plaintext "
            "in the finance page's IBM Multi-GNN tab, beside its twin, IBM's Multi-PNA+EU (finance_aml.gnn). "
            "Message passing over the whole graph needs every account's neighbourhood at scoring time, which the "
            "browser holds here only for these 16 transfers. Bilgi et al. (arXiv:2610.18054v2, preprint) run an "
            "edge-centric GNN under CKKS on the IBM AML benchmark at 5.31 s per queried transaction (1.65 s amortized "
            "over a batch of 16) with HEonGPU on one RTX 5090, with the graph held in plaintext by the server - "
            "server-side evaluation only, since those figures exclude the client's encryption and decryption, key "
            "generation and network communication - and its encrypted predictions agree with those of the same network "
            "in plaintext, its ReLU replaced by a degree-5 polynomial, on 99.25% of 2,000 test seed edges. Nor is Multi-PNA the strongest published model on Egressy et al.'s split: the published version of MEGA (TMLR 08/2026) "
            "re-runs it at 67.35 +/- 2.89 on Small HI, below FraudGT, Multi-FraudGT and every "
            "MEGA variant in its table."
        ),
    ),
    ModelSpec(
        usecase="medical_fl",
        tier="t2_industry",
        key="medical_fl.resnet18",
        label="ResNet-18 on BreastMNIST",
        architecture="ResNet-18 @28px",
        params=None,
        dataset=DS_BREASTMNIST,
        metric=M_BREASTMNIST_RESNET18,
        artifacts=_ONNX_PAIR,
        hf_repo="qsh-medical-breastmnist-resnet18",
        eval_split="the official BreastMNIST test split, whole",
        notes=("The small tier: fits the browser comfortably and has a clean published baseline. "
               "Its training regime is not the baseline's: torchvision's 7x7 stride-2 stem with "
               "max-pool, early-stopped at 39 of at most 60 epochs at lr 3e-4 (manifest.json), "
               "where MedMNIST v2's 28-px ResNets use a 3x3 stride-1 stem without max-pool and 100 "
               "epochs at lr 1e-3. Close, not like for like. It is the teacher of the page's three encrypted "
               "BreastMNIST models: the CKKS-evaluable CNN student (medical_fl.student), the fully encrypted "
               "square-activation student (medical_fl.square_student) and the encoder with an encrypted square head "
               "(medical_fl.encoder_square_head). MedMNIST states that its dataset is NOT intended for clinical use, "
               "and neither is this model."),
    ),
    ModelSpec(
        usecase="medical_fl",
        tier="t2_industry",
        key="medical_fl.resnet50",
        label="ResNet-50 on BreastMNIST (published comparison)",
        architecture="ResNet-50 @28px, 1-channel stem, trained from random initialisation",
        params=None,
        dataset=DS_BREASTMNIST,
        metric=M_BREASTMNIST_R50,
        artifacts=_ONNX_PAIR,
        hf_repo="qsh-medical-breastmnist-resnet50",
        eval_split="the official BreastMNIST test split, whole, the same rows as medical_fl.resnet18",
        notes=(
            "Trained to check an ordering in MedMNIST v2's benchmark table rather than to win: the "
            "table lists ResNet-50 at AUC 0.857 against ResNet-18's 0.901 on this corpus, and this "
            "model's result is reported whichever way it falls. The regime here is not the "
            "table's: torchvision's 7x7 stride-2 stem with max-pool, early-stopped at 27 "
            "of at most 60 epochs at lr 3e-4, against MedMNIST v2's 3x3 stride-1 stem without "
            "max-pool and 100 epochs at lr 1e-3. It replaces a DenseNet-121 "
            "entry that named a dataset with no loader, no fetch command and no artefact directory, "
            "and linked a Hugging Face repo that did not exist. Architectures benchmarked only "
            "ImageNet-pretrained (AlexNet, VGG16, DenseNet-121, EfficientNet-B4 in MedMNIST+) are "
            "deliberately absent: this project dropped ImageNet weights over redistribution terms, "
            "so their published numbers are not comparable to a from-scratch run. No student is "
            "distilled from this model: the page's three encrypted BreastMNIST models, the CKKS-evaluable CNN student "
            "(medical_fl.student), the fully encrypted square-activation student (medical_fl.square_student) and the "
            "encoder with an encrypted square head (medical_fl.encoder_square_head), learn from the ResNet-18 "
            "(medical_fl.resnet18). MedMNIST states that its dataset is NOT intended for clinical "
            "use, and neither is this model."
        ),
    ),
    ModelSpec(
        usecase="medical_fl",
        tier="t1_crypto",
        key="medical_fl.student",
        # "FHE-feasible diagnostic CNN" until Round 86, republished with the owner's approval: MedMNIST states
        # its data is not for clinical use and the page says nothing on it is a diagnosis. It is the Hub card's
        # title, and `test_the_caveat_leaves_the_published_card_unchanged` holds the card to the README.
        label="CKKS-evaluable BreastMNIST CNN student",
        architecture="1 conv block (1->4ch, 3x3), avg-pool, dense head, 14x14 input",
        params=None,
        dataset=DS_BREASTMNIST,
        metric=M_BREASTMNIST_STUDENT,
        runs_encrypted=True,
        artifacts=_STUDENT_ARTIFACTS_TORCH,
        hf_repo="qsh-medical-breastmnist-ckks-student",
        eval_split="the official BreastMNIST test split, whole, at 14x14",
        notes=("Genuine encrypted convolution (im2col + CKKS dot_plain), but not end to end under "
               "CKKS. In the browser each layer's output is decrypted, ReLU and average pooling run "
               "in plaintext in the client, and the class is the argmax of decrypted logits; the "
               "pipeline's MPC argmax step runs on the WDBC logistic regression's logits, which the client has "
               "already decrypted, not on this CNN (the separate path below runs this CNN's ReLUs and argmax in "
               "garbled circuits). The full "
               "deployment's hybrid path, which runs a federated CNN of this shape rather than these "
               "weights, keeps ReLU on secret shares (MPyC) and pools each share locally; its masked "
               "conversion masks every CKKS slot the client can decode, and each run bounds the "
               "client's whole view (see qsh.mpc.secret_inference). In the browser each layer's bias "
               "is added under encryption and every slot but its outputs is masked and flooded "
               "before the client decrypts, so the client decrypts the layer outputs and nothing "
               "else. A separate path on the page runs one held-out image through this student with "
               "no activation in either party's hands: CKKS for the convolution and the dense layers, "
               "every slot masked before the client decrypts, and Polytune garbled circuits for the 800 "
               "ReLUs and the argmax; its class matched the clear network on all 156 test images. "
               "MedMNIST states that its dataset is NOT intended for clinical use, and neither "
               "is this model."),
    ),
    # The fully encrypted medical student (Round 86, 2026-11-19), the owner's choice of that day: pre-registered in
    # `references/medical-square-student-preregistration.md` and its addendum for parameter set A2, trained, run under CKKS
    # and exported by `scripts/train/medical_square_student.py`. After `medical_fl.student`, so neither the medical
    # page's default model nor its headline moves. Published on the owner's approval of the card, 2026-11-19.
    ModelSpec(
        usecase="medical_fl",
        tier="t1_crypto",
        key="medical_fl.square_student",
        label="Fully encrypted BreastMNIST CNN student (square activation)",
        architecture="1 conv block (1->4ch, 3x3, batch norm folded), x^2, avg-pool, dense 196->2, 14x14 input",
        params=None,
        dataset=DS_BREASTMNIST,
        metric=M_BREASTMNIST_STUDENT,
        runs_encrypted=True,
        artifacts=_STUDENT_ARTIFACTS_TORCH,
        hf_repo="qsh-medical-breastmnist-ckks-square-student",
        eval_split="the official BreastMNIST test split, whole, at 14x14",
        notes=("End to end under CKKS, with no layer decrypted in between: the client encrypts the image's nine "
               "convolution taps, the evaluator multiplies by the kernel taps, adds the bias, squares, and takes one "
               "inner product per class with the dense weights averaged over each pooling window, and the client "
               "decrypts two logits. That is multiplicative depth 3, so it runs in its own CKKS context rather than "
               "the page's (60+40+40+60 allows two rescales): N=8192 with 48+34+34+34+52 bits (A2) or N=16384 with "
               "60+40+40+40+60 (B), both within the HomomorphicEncryption.org standard's 128-bit post-quantum bound. "
               "Pre-registered criteria, five seeds: test AUC 0.8435 (sd 0.0198) against 0.8182 (sd 0.0045) for the "
               "published student's architecture trained by the same recipe; the exported seed, chosen by validation "
               "AUC, scores 0.8198. Under CKKS on all 156 test images the decrypted logits are within 3.1e-4 (A2) "
               "and 6.1e-5 (B) of the plaintext ones, with no decision changed; a first N=8192 set with a 30-bit "
               "scale missed the 1e-3 limit on every image and is not offered. Its operating point is the argmax, as "
               "pre-registered: it flags 66 of the 156 test images as malignant and catches 31 of the 42 malignant "
               "ones (recall 0.738, specificity 0.693), so its accuracy, 0.705, is below the 0.731 of always "
               "answering benign; the CKKS-evaluable CNN student's (medical_fl.student) argmax flags 42 (recall 0.571, "
               "specificity 0.842). The medical page runs this model end to end under CKKS in a Web Worker on the 156 "
               "official test images, both pinned Hub files. MedMNIST "
               "states that its dataset is NOT intended for clinical use, and neither is this model."),
    ),
    # The 3D nodule student (Round 86, batch 4; the owner's choice of 2026-11-25 to stage it on the Hub, privately first).
    # Pre-registered in `references/medical-nodule3d-square-student-preregistration.md` and its addendum, trained, run
    # under CKKS and exported by `scripts/train/medical_nodule3d_student.py` and `scripts/export_nodule3d_student.py`.
    # After the 2D students, so the medical page's default model and headline do not move. The page runs it from the
    # site's own copy with twelve test crops (`web/public/data/medical/nodule3d_square_student.json`), not from the Hub.
    ModelSpec(
        usecase="medical_fl",
        tier="t1_crypto",
        key="medical_fl.nodule3d_square_student",
        label="Fully encrypted LIDC-IDRI 3D nodule CNN student (square activation)",
        architecture=("1 conv block (1->4ch, 3x3x3, batch norm folded), x^2, 2x2x2 avg-pool, dense 4*14^3->2, "
                      "28x28x28 input (a 28 mm cube at 1 mm)"),
        params=22066,
        dataset=DS_LIDC_IDRI,
        metric=M_LIDC_NODULE3D,
        runs_encrypted=True,
        artifacts=(ArtifactSpec("weights.json", "json", "none", "browser"),),
        hf_repo="qsh-medical-lidc-nodule3d-ckks-square-student",
        # `scripts/export_nodule3d_student.py` writes the sample and states this split in it (SAMPLE_SPLIT).
        eval_split=("twelve of the 347 test nodules of the 148 held-out patients: the first six labelled malignant and "
                    "the first six benign in the records' order, fixed by section 4 of "
                    "references/medical-nodule3d-square-student-preregistration-addendum.md before any model "
                    "was trained"),
        notes=("End to end under CKKS, with no layer decrypted in between: the client encrypts a crop's 27 convolution "
               "taps, the evaluator convolves, squares and applies the pooled dense layer on the ciphertexts, and the client "
               "decrypts two logits; multiplicative depth 3, under N=8192 with 48+34+34+34+52 bits (A2) or N=16384 with "
               "60+40+40+40+60 (B), both within the HomomorphicEncryption.org standard's 128-bit post-quantum bound. "
               "Distilled with soft labels from the best of three pre-registered teacher candidates, each scored out of fold "
               "over the training patients (a 3D ResNet-18 trained from scratch 0.874, TotalSegmentator's nodule size 0.786, "
               "CT-FM's linear probe 0.641; the ResNet-18 taught; no teacher is published). Pre-registered criteria, five "
               "seeds: test AUC 0.907 (sd 0.009) against 0.882 (sd 0.027) for the same network with a ReLU; the first "
               "pre-registered criterion asked for at least the control's mean minus 0.03. The exported seed, 5, chosen by validation AUC as "
               "pre-registered, scores 0.893 on test (95 % interval over test patients 0.848 to 0.933), the lowest of the "
               "five square seeds there. Under CKKS on all 347 test crops the decrypted logits are within 3.2e-5 (A2) and "
               "1.6e-5 (B) of the plaintext ones, with no decision changed. The labels are the readers' median malignancy "
               "rating, not a diagnosis. For research and demonstration only, not for clinical use."),
    ),
    # The teacher-guided client encoder with an encrypted square head (Round 86, batch 19): R1b of
    # `references/medical-encoder-head-second-preregistration.md`, the page's choice by its rule, exported by
    # `scripts/export_medical_encoder_square_head.py`; to the Hub privately first and to the page on the owner's choice of
    # 2026-11-30. After the 2D and 3D students, so the medical page's default model and headline do not move.
    ModelSpec(
        usecase="medical_fl",
        tier="t1_crypto",
        key="medical_fl.encoder_square_head",
        label="Teacher-guided BreastMNIST client encoder with an encrypted square head",
        architecture=("encoder in the clear: six 3x3 convolutions (64, 128, 256 channels, batch norm, ReLU), global "
                      "average pool, dense to 128; head under CKKS: standardise, dense 128->16, x^2, dense 16->2; "
                      "28x28 input"),
        params=1179250,
        dataset=DS_BREASTMNIST,
        metric=M_BREASTMNIST_ENCODER_HEAD,
        runs_encrypted=True,
        artifacts=(ArtifactSpec("onnx/model.onnx", "onnx", "fp32", "browser"),
                   ArtifactSpec("onnx/encoder.onnx", "onnx", "fp32", "browser"),
                   ArtifactSpec("weights.json", "json", "none", "browser")),
        hf_repo="qsh-medical-breastmnist-encoder-square-head",
        eval_split="the official BreastMNIST test split, whole, at 28x28",
        notes=("Split inference: the client runs the encoder in the clear on its own image and encrypts the 128 latents; "
               "the square head runs on the ciphertexts under CKKS (N=8192 with 48+34+34+34+52 bits, A2, or N=16384 with "
               "60+40+40+40+60, B, both within the HomomorphicEncryption.org standard's 128-bit post-quantum bound and "
               "the classical estimates of Bossuat et al.'s 2025 guidelines, IACR CiC 1(4), Table 5.2), and the client "
               "decrypts two logits. The encoder is teacher-guided: "
               "fitted to the pooled features of this page's ResNet-18 (medical_fl.resnet18) by function matching on "
               "unlabelled breast ultrasound (BreastMNIST's training images, BUS-UCLM, BUSI_WHU, Rodrigues 2017 and half "
               "of BUS-BRA's patients; the last four CC BY 4.0, BreastMNIST under the CC BY 4.0 MedMNIST asserts), and the head on the teacher's soft labels, so this is the "
               "teacher's representation in a 1.2 M-parameter network. Pre-registered (R1b of "
               "references/medical-encoder-head-second-preregistration.md), judged on the 104 test images without a "
               "near-duplicate: test AUC 0.9091 over five seeds against 0.8393 for the refitted fully encrypted square "
               "student and 0.9134 for the teacher, and a one-sided paired DeLong test of the exported seeds (0.9171 "
               "against 0.8219 on those 104) survives Holm's correction over four arms; the exported seed, chosen by "
               "validation AUC, scores 0.9229 on all 156, where the five seeds average 0.9106, below the published "
               "ceiling of 0.919 (Google AutoML Vision in MedMNIST v2). Under CKKS over 30 runs per parameter set on all "
               "156 images the decrypted logits are within 3.3e-6 (A2) and 1.2e-7 (B) of the plaintext ones, "
               "with no decision changed. On two other sites, pre-registered "
               "(references/medical-r1b-external-sites-preregistration.md) and judged on whole images: on 935 images of "
               "BUS-BRA's patients outside the unlabelled pool, a site whose other patients' images the encoder had seen "
               "without labels, AUC 0.633 against 0.578 for the fully encrypted square student (one-sided paired DeLong "
               "p = 0.0024, Holm's correction over the two sites); on BrEaST-Lesions-USG's 256 images, a site it never "
               "saw, 0.514 against 0.629, not better. Its BreastMNIST AUC does not carry to a site it never saw, nor "
               "fully to BUS-BRA. "
               "Its weights are public, so a client can also reach the same decision in the "
               "clear. MedMNIST states that its dataset is NOT intended for clinical use, and neither is this model."),
    ),
    # The chest X-ray federation's FedAvg ResNet-18 (Round 86). Exported by `scripts/train/export_cxr_fedavg.py` and checked
    # by `scripts/data/check_cxr_preupload.py` before any upload, as the owner asks. Uploaded to a private repository for the
    # owner's review (2026-11-14) and made public with the owner's approval on 2026-11-15.
    ModelSpec(
        usecase="medical_fl",
        tier="t2_industry",
        key="medical_fl.cxr_fedavg",
        hf_repo="qsh-medical-cxr14-fedavg-resnet18",
        label="ResNet-18 on NIH ChestX-ray14, Effusion, FedAvg over four simulated hospitals",
        architecture="ResNet-18 @224px, 1-channel stem, one logit, trained from random initialisation",
        params=None,
        dataset=DS_NIH_CXR14,
        metric=M_CXR_EFFUSION,
        # The classifier pair first, so a lookup by precision finds the classifier; then the same network up to its pooled
        # features, for a head trained in the browser or one evaluated under CKKS, with its own checks.
        artifacts=_ONNX_PAIR + (
            ArtifactSpec("onnx/features.onnx", "onnx", "fp32", "browser"),
            ArtifactSpec("onnx/features_int8.onnx", "onnx", "int8", "browser"),
            ArtifactSpec("features_report.json", "json", "none", "both"),
        ),
        eval_split="the official ChestX-ray14 test split, 16 films, four for each class and view",
        notes=("The medical page's chest X-ray federation, recorded offline (`scripts/train/medical_cxr_fl.py`): NIH's "
               "train_val patients placed in four simulated hospitals by how well each patient's AP share matches a "
               "hospital's target (realised AP shares 11.9% to 77.4%), then 12 FedAvg rounds of one local epoch, AdamW at "
               "1e-3, batch 128, at 224 px from random initialisation. This is the first of three seeds, fixed before "
               "training; the three score 0.803 to 0.806 on the official test split. The hospitals are simulated from one "
               "archive, so the federation shows what a split by view does, not what four institutions would. What it "
               "learned besides effusion: among films without effusion its score runs higher on AP films (the score alone "
               "tells the views apart with AUROC 0.64), and a linear probe on its pooled features tells AP from PA with "
               "AUROC 0.991, though an untrained network's features already reach 0.990: the view is in any such network's "
               "features, not something this training added. Its class-activation maps put their maximum inside NIH's 153 "
               "Effusion boxes 22% of the time, against 3% for a map that always points at the centre. Inputs must be "
               "prepared as the set was: the 1024 px PNG resized to 224 px by Pillow's bilinear filter, then pixel/255 "
               "(the graph normalises). With Pillow's five other filters, or bilinear sampling without a low-pass (what "
               "PyTorch's interpolate without antialias, or a GPU texture lookup without mipmaps, computes), the test AUROC "
               "stays between 0.805 and 0.806, but 182 to "
               "620 of the 25,589 decisions at the operating point change (the repository's "
               "`docs/measurements/cxr-preupload-2026-11-14.json`). The operating point is the logit at which the "
               "hospitals' validation images first reach a sensitivity of 0.80. The labels were mined from reports (Effusion's positive predictive value 70 to 74% on a radiologist's re-read). "
               "`onnx/features.onnx` and its int8 twin are the same network up to its 512 pooled features, for a head "
               "trained in a browser or one evaluated under encryption; the network's own last layer on the int8 "
               "features scores AUROC 0.806 on the test split (`features_report.json`). `eval_sample.json` holds 16 "
               "films of the official test split at 224 px, four for each class and view, from distinct patients, "
               "under NIH's terms with its credit; the int8 graph classifies 10 of them correctly at the operating "
               "point, which shows the model running and not how well it ranks. For research "
               "and demonstration only: not for clinical use, and not a medical device."),
    ),
    # ---------------- genomics ----------------
    ModelSpec(
        usecase="genomics",
        tier="t2_industry",
        key="genomics.prs",
        label="Polygenic risk score (published effect weights)",
        # PGS000783's development method per the PGS Catalog REST record (method_name, read 2026-11-26) and the
        # score's article; PGS000072's variants were chosen at P < 5e-8, MAF > 1% and r2 > 0.3 (its record, read
        # 2026-10-31).
        architecture=("per-variant effect-weight vector over 158 of PGS000783's 162 variants (PGS000072's "
                      "variants that reached P < 5e-8 in the BCAC meta-analysis; weights are inverse-variance, "
                      "beta/SE)"),
        params=None,
        dataset=DS_PGS_CATALOG,
        metric=M_PRS,
        artifacts=(ArtifactSpec("weights.json", "json", "none", "both"),),
        hf_repo=None,          # no Hub repo: the weights are PGS000783's published ones, served with the page
        runs_encrypted=True,   # a dot product: the rare case that is both clinical standard and FHE-native
        notes=(
            "WHAT RUNS UNDER CKKS: the full score, in the browser and in the Python backend. One person's effect-allele dosages "
            "at every variant are encrypted together in one CKKS ciphertext; the effect weights stay "
            "in plaintext and are applied by one multiply-plain; rotate-and-add sums the products "
            "into one slot, and the decrypted score is compared with a cut, the 90th percentile of "
            "the plaintext score within the person's own 1000 Genomes super-population (since 26 November "
            "2026: in the browser from statistics over all 2,504 individuals, which the payload carries "
            "as aggregates; in Python over the individuals of that super-population the loader reads), by "
            "linear interpolation between order statistics; the pooled cut over every super-population is "
            "reported beside it, not used, because pgsc_calc asks for ancestry-normalised outputs. "
            "A demo cut, not a clinical threshold. The browser and the backend also score every panel individual "
            "encrypted and report the largest score deviation and how often the high-risk flag "
            "agrees with the plaintext one. "
            "Not a neural network, and presenting a genomic foundation model as a PRS method would be "
            "the most obvious credibility hole available. Evaluation must be stratified by genetic "
            "ancestry, and what is measured here is a distribution shift, NOT an AUROC drop: 1000 "
            "Genomes is a reference panel carrying no breast-cancer case/control status, so no AUROC is "
            "computable from it and the training script records none rather than inventing one. "
            "PGS000783 is a breast-cancer score of Kachuri et al. (Nat Commun 11:6084, 2020; CC BY 3.0 IGO): "
            "the 162 of PGS000072's genome-wide significant variants that reached P < 5e-8 in the BCAC "
            "meta-analysis, each weighted by beta/SE, so a score is a sum of z-statistics rather than of log "
            "odds; a person is read against percentiles of their own group, which that scale does not change. "
            "158 of them have a 1000 Genomes phase 3 genotype for every one of the 2,504 individuals and are "
            "scored; the other 4 are left out, never filled in, and the dosage files and the payload name each "
            "with its reason. PGS000072, the score this page used before 26 November 2026, is "
            "retired and its files are kept. The finding is the rows above giving each super-population's share "
            "above the global cut: one globally-set high-risk cut flags a far larger share of one super-population than "
            "of another, a gap that allele-frequency and linkage-disequilibrium differences between the "
            "groups can produce on their own (Martin et al., Nat Genet 51:584, 2019), and which this "
            "panel, carrying no case/control status, cannot split into frequency and risk. Read those "
            "rows, not this sentence - they are recomputed on every training run, so no figure quoted "
            "in prose here can drift away from them. The published European AUROC comes from a "
            "phenotyped UK Biobank cohort, which is why it cannot be reproduced on this page."
        ),
    ),
    # ---------------- satellite ----------------
    ModelSpec(
        usecase="satellite_comms",
        tier="t2_industry",
        key="satellite_comms.telemanom",
        # "(per channel)" until Round 86: it is ONE network over channels 41-46, predicting all six, which is
        # ESA-ADB's Telemanom-ESA design and not original Telemanom's one model per channel.
        label="Telemanom LSTM forecaster (one model over six channels, as Telemanom-ESA)",
        architecture=("2 x LSTM(80), sequence length 250, dropout 0.3, a 10-step forecast served by its first step, "
                      "Telemanom's non-parametric dynamic threshold with pruning per channel"),
        params=None,
        dataset=DS_ESA_ADB,
        metric=M_ESA,
        artifacts=_ONNX_PAIR,
        hf_repo="qsh-satellite-telemanom-esa",
        eval_split=(
            "windows drawn at random from the held-out test half's windows that touch no label, ESA-ADB's own "
            "Mission1 split from 2007-01-01"),
        notes=(
            "Report ESA-ADB's corrected event-wise F0.5, never point-adjusted F1. Always run a trivial baseline "
            "alongside: a windowed isolation forest scores highest on the ESA-ADB Mission2 lightweight subset in the "
            "paper's Table 2 (Table 4 of the DMLR version; all events, 0.949), though not on Mission1, where it reads below 0.001 in ESA-ADB's own "
            "tables and does here too. "
            "RETRAINED by ESA-ADB's Telemanom-ESA recipe (see the metric's baseline_source). The record "
            "holds two arms from one model. The project's result is the plain zero-order hold at an error floor chosen "
            "on the validation months, inputs a deployed detector could compute. The replication arm applies the two "
            "steps of ESA-ADB's published figure this project does not take as its own, the label-reading restoration "
            "of annotated samples and the paper's floor, and it reproduces that figure. The floor skips the windows "
            "whose errors stay small; without one, both arms land near the benchmark's plain Telemanom-ESA (0.090). "
            "The record's ESA-ADB score rows hold both of ESA-ADB's readings, anomalies alone and all events, for every arm "
            "and floor, and a third reading that requires k channels to agree in place of a floor. Its k is chosen on the validation months, where every k from 2 to 6 finds both anomalies with "
            "no false alarm and the time-level TNR alone picks the largest: it scores lower than the floor on "
            "anomalies and higher on all events, because it keeps rare events the floor drops. "
            "Its int8 graph quantises only the output layer. onnxruntime's dynamic quantiser converts an LSTM only "
            "when both of its weight tensors are stored constants, and the exported graph computes them, so both "
            "LSTM layers stay fp32 and the int8 file is nearly the size of the fp32 one. "
            "Earlier models, kept as history: at first the weights carried a z-score fitted on the whole series; "
            "a later model, trained at 300 s on a 70/30 cut whose test window held 3 events, flagged 2 of "
            "441,600 points and scored 0. An early note claimed it was 22x worse than persistence, a probe that "
            "resampled at 60 s against a model trained at 300 s, and the lesson stands: preprocessing for any "
            "evaluation is read from this record, never hardcoded, which scripts/prep_model_inputs.py does."
        ),
    ),
    ModelSpec(
        usecase="satellite_comms",
        tier="t1_crypto",
        key="satellite_comms.student",
        # A linear next-step forecaster since Round 86 (the owner's choice of 2026-11-07); a logistic classifier of
        # the teacher's flags until then, which could not follow the retrained teacher.
        label="CKKS-linear telemetry forecaster student",
        architecture=("linear next-step forecaster over the last 8 rows x 6 channels (288 weights + 6 biases), "
                      "evaluated under CKKS; the client thresholds the decrypted forecast with Telemanom's procedure"),
        params=None,
        dataset=DS_ESA_ADB,
        metric=M_ESA,
        artifacts=_STUDENT_ARTIFACTS,
        hf_repo="qsh-satellite-telemanom-ckks-student",
        runs_encrypted=True,
        eval_split=(
            "one contiguous stretch of the held-out test half, ESA-ADB's own Mission1 split from 2007-01-01: the three "
            "days where the student's pipeline detects the most anomalies, so that the page has flags to reproduce"),
        notes=(
            "A LINEAR NEXT-STEP FORECASTER, trained by scripts/train/satellite_student_forecaster.py "
            "from the published teacher. The logistic student before it classified the teacher's flags from 8 rows "
            "and could not follow the retrained teacher, because a threshold on a forecast error is not linear in "
            "the window. A forecast is close to linear in the last rows, and Telemanom's thresholding needs nothing "
            "else. So the encrypted part is the forecast: six dot products with the last 8 z-scored rows, ridge-fitted "
            "to the teacher's own forecasts on its unlabelled training windows. The client decrypts the forecast and "
            "thresholds it with the teacher's procedure at the teacher's floor, in plaintext. The record holds the "
            "pipeline's event scores beside the teacher's over the whole test half, the forecast errors of both "
            "against persistence, and the same model fitted to the truth instead of the teacher. "
            "The page scores this student end to end on its published stretch: its forecasts in plaintext and "
            "under CKKS (encryptedLinearBatch), Telemanom's thresholding in a TypeScript port checked flag for flag "
            "against the Python, and ESA-ADB's scorer in a port checked against the Python. Its weights.json carries "
            "the z-score constants, because the thresholding works in raw units."
        ),
    ),
    ModelSpec(
        usecase="satellite_comms",
        tier="t2_industry",
        key="satellite_comms.opssat",
        label="OPS-SAT segment anomaly detector",
        architecture="gradient-boosted trees over 18 published per-segment features + `sampling`",
        params=None,
        dataset=DS_OPSSAT_AD,
        metric=M_OPSSAT,
        artifacts=_ONNX_PAIR,
        hf_repo="qsh-satellite-opssat-ad",
        eval_split="the benchmark's own test partition, whole: a stratified random split, not a temporal one",
        notes=(
            "Segment CLASSIFICATION on real OPS-SAT telemetry, which is a different task from the "
            "Telemanom forecaster (satellite_comms.telemanom): this one is scored against the 30 algorithms published "
            "with the dataset, not against persistence, and the two numbers must not be read as a "
            "comparison. Chosen because its corpus is CC BY 4.0 and small, so the whole test "
            "partition can be redistributed alongside the weights. The benchmark's split is "
            "stratified random, so these scores do not measure generalisation over time. The "
            "published ONNX graph reproduces the scikit-learn model on the test partition, so its "
            "accuracy there is the 0.9660 recorded here, and the browser's re-score reproduces it. "
            "Earlier the evaluation sample rounded every feature to 6 decimals, which "
            "flipped 8 of the 529 decisions: the re-score read 0.9509, and an earlier version of this note blamed the "
            "export."
        ),
    ),
    ModelSpec(
        usecase="satellite_comms",
        tier="t1_crypto",
        key="satellite_comms.opssat_student",
        label="CKKS-linear OPS-SAT segment student",
        architecture=("logistic regression over the quadratic expansion (209 terms) of the 18 "
                      "published per-segment features + `sampling`"),
        params=None,
        dataset=DS_OPSSAT_AD,
        metric=M_OPSSAT,
        artifacts=_STUDENT_ARTIFACTS,
        hf_repo="qsh-satellite-opssat-ckks-student",
        runs_encrypted=True,
        eval_split="the benchmark's own test partition, whole: a stratified random split, not a temporal one",
        # What the student IS, first: the 209-term expansion. The lead sentence described the 19-feature student it
        # replaced, and it is the one sentence the page shows unfolded (the satellite content review of 2026-12-05).
        notes=("The student fits over the QUADRATIC expansion of the 19 published features, 209 terms, still one "
               "packed dot product under CKKS at a linear model's multiplicative depth, because the expansion is "
               "a function of the plaintext input and is computed before encryption; so the encrypted tier runs on "
               "the published feature set rather than on a reduction of it. The 209 terms pad to 256 slots, 16 times fewer than "
               "the ring's 4,096, so each ciphertext packs 16 rows and the slots set the batching (34 "
               "ciphertexts for 529 segments), not a limit on the feature map; the cipher was never the "
               "binding constraint here - the feature map was. Measured: "
               "minority-class F1 0.8649 -> 0.9043, AUC-PR 0.9275 -> 0.9681 (0.968055 against the "
               "teacher's 0.968107, equal at four decimals). The satellite page evaluates this student "
               "under CKKS in the browser on all 529 test segments, as a check of agreement with "
               "plaintext. It does not decide the page's verdict, and the client computes the "
               "expansion and the z-scoring before encrypting."),
    ),
    # ---------------- telecom / defence ----------------
    ModelSpec(
        usecase="telecom_ids",
        tier="t2_industry",
        key="telecom_ids.transformer",
        label="Encoder-only Transformer IDS",
        architecture="4 layers, 8 heads, d_model 128, FFN 512, GELU, learnable [CLS]",
        params=None,
        dataset=DS_CICIDS2017_FIXED,
        metric=M_IDS,
        artifacts=_ONNX_PAIR,
        hf_repo=None,          # trained on a research-only corpus; weights stay local
        notes=(
            "NOT TRAINED IN THIS REPOSITORY, and an earlier revision of this note said otherwise. It "
            "read 'Trained on the Engelen-corrected corpus locally', which nothing here corroborates: "
            "there is no `telecom_ids.transformer` key in `models/metrics.json`, no entry in "
            "`ARTIFACT_DIRS`, no directory under `models/`, and no test asserting any of it. The "
            "`ModelPanel` printed that sentence directly beside its own 'Not trained in this build - no "
            "measured metrics', so the same panel asserted both. A local run nobody can point at is not "
            "a training claim. Weights would in any case not be published: the redistribution terms of "
            "the corrected dataset are unverified, which is why `hf_repo` is None."
        ),
    ),
    ModelSpec(
        usecase="telecom_ids",
        tier="t2_industry",
        key="telecom_ids.qml",
        # The key keeps its name; the label says what the published artefact IS. The ONNX graph on
        # the Hub, and the one the browser runs and verifies, is the 200-tree random forest
        # (scripts/train/telecom_ids.py exports `rf`). The two quantum models are trained offline
        # and recorded in models/metrics.json; no page runs them.
        label="Random-forest QKD-attack classifier, with quantum-kernel SVC and QNN comparisons",
        architecture=("published ONNX: a 200-tree scikit-learn random forest over 7 telemetry "
                      "features. Offline comparisons, not in the ONNX: a quantum-kernel SVC (PCA "
                      "-> angle embedding; its fidelity kernel is exactly the classical product "
                      "kernel prod cos^2((x_i - x'_i)/2)) and a variational QNN "
                      "(StronglyEntanglingLayers, 25 parameters)"),
        # 25 is the QNN's parameter count, not the forest's.
        params=25,
        dataset=DS_QKD_ATTACK_SYNTH,
        metric=M_QML_IDS_PUBLISHED_RF,
        # The published repo carries onnx/model.onnx (an ai.onnx.ml graph, so int8 is skipped:
        # a tree/kernel model keeps its parameters in node attributes). Declaring only
        # weights.json meant browserModels() found nothing runnable and the page reported
        # "nothing to verify" for a model that is published, pinned and browser-runnable.
        artifacts=(ArtifactSpec("onnx/model.onnx", "onnx", "fp32", "both"),
                   ArtifactSpec("feature_spec.json", "json", "none", "both")),
        hf_repo="qsh-telecom-qml-ids",
        eval_split="the held-out quarter of the seed-42 stratified split, whole",
        # "on identical data" until Round 86: the quantum models are binary and each trains on its own
        # smaller draw (scripts/measure_telecom_quantum_like_for_like.py).
        notes=("The published model and its headline macro F1 are the random forest's. The "
               "quantum-kernel SVC and the variational QNN, recorded at training time and not run on "
               "the page, are BINARY attack-against-normal classifiers, each trained on its own smaller "
               "draw (60 and 120 rows per class), so their macro F1, 0.832 and 0.467, averages two "
               "classes; the QNN predicts attack for every row, and 0.467 is that constant predictor's "
               "score. On each one's own split and labels a forest trained the same way scores 1.0 and "
               "0.990 (docs/measurements/telecom-quantum-like-for-like-2026-11-07.json). The SVC's "
               "kernel uses no entangling gate, so it is computable classically in closed form."),
    ),
    ModelSpec(
        usecase="telecom_ids",
        tier="t2_industry",
        key="telecom_ids.nidd",
        label="5G-NIDD network-attack classifier (9 classes)",
        architecture="gradient-boosted trees over 46 flow-statistic features",
        params=None,
        dataset=DS_5G_NIDD,
        metric=M_NIDD,
        # `_ONNX_FP32_ONLY`, like finance_aml.gbm. A tree ensemble exports as a single
        # ai.onnx.ml TreeEnsembleClassifier whose thresholds live in node attributes, so
        # `is_quantizable()` returns False and NO int8 graph is ever written. Declaring one would
        # point the browser -- which prefers int8 -- at a file that 404s at the pinned revision.
        artifacts=_ONNX_FP32_ONLY,
        hf_repo="qsh-telecom-5g-nidd-gbm",
        eval_split="a per-class-floored draw from the held-out quarter of the seed-42 stratified split",
        notes=(
            "NETWORK-LAYER flow classification on real 5G traffic. This is a DIFFERENT TASK from "
            "the QKD-layer attack classifier on this same page, with zero overlap in label space "
            "or feature space, so neither score is the other's baseline. "
            "REFITTED ON CLEANED ROWS AND WITHOUT THE FILE LABEL, the two facts that "
            "explain every number here. The published file holds one attacker's UDP flood twice, "
            "the same 281,529 flows labelled Benign in one base station's file and UDPFlood in the "
            "other's, and the Benign copies are removed. An earlier fit also read the IdleTime "
            "column, which names the file a flow came from, not anything the flow did. "
            "ACCURACY IS 0.9979 AND MACRO F1 0.9972 on the 233,591-flow test quarter of 934,361 flows. On the rows "
            "as published the "
            "same fit scores accuracy 0.7616, no model reading these 46 columns can pass 0.7685 "
            "there, and training on one base station and testing on the other gives 0.42 and 0.61. "
            "On the cleaned rows that test gives 0.9973 and 0.9877 (`cross_base_station`). "
            "A LINEAR MODEL ON THE NUMERIC COLUMNS REACHES ACCURACY 0.9838, because each attack class "
            "was produced by its own tool against its own service. Two weak spots remain: trained "
            "on the second base station, SYNFlood on the first scores F1 0.22, and without the TTL "
            "and hop columns UDPScan across base stations falls to F1 0.04 to 0.05, since nmap's raw probes "
            "carry a TTL of their own. "
            "THE LEAK COUNTERFACTUALS ARE RECORDED EVERY RUN. Restoring the corpus's integer row "
            "identifiers or the file label takes accuracy to about 1.0000, a shortcut of the kind "
            "Engelen et al. (WTMC 2021) found in CIC-IDS2017. \"Published baselines this is measured against\", on "
            "this card, says what that means for the published figures on these rows. "
            "NO STUDENT IS DISTILLED FROM THIS MODEL: the page's QKD-layer encrypted tier runs "
            "telecom_ids.student, distilled from the QKD-attack random forest (telecom_ids.qml). The "
            "page also scores 5G-NIDD flows under CKKS: with a square network trained on the labels on a time split "
            "in each capture file, without six identifier-like columns named below (since 28 November 2026, in place "
            "of the linear model it ran from 26 November; references/telecom-nidd-square-student-preregistration.md), "
            "and with the linear model the corpus's two "
            "base stations federated (telecom_ids.nidd_federated), none distilled from this model. "
            "UNDER LEAKAGE-AWARE PROTOCOLS (27 November 2026). Hameed and Ibrahim (J. Cybersecur. Priv. 6(6):205, 2026) "
            "(their LEAF protocol) find that random splits of flows and eight identifier-like columns inflate 5G-NIDD "
            "scores (Seq, sHops, dHops, sVid, dVid, SrcTCPBase, DstTCPBase and RunTime; the six from sHops to "
            "DstTCPBase are inputs here), so this recipe was "
            "run again, as pre-registered before any fit (references/telecom-nidd-clean-protocols-preregistration.md), "
            "five seeds each. By the mean of the two stations' macro F1: 0.9972 on the random split, 0.9923 on a time "
            "split in each capture file, 0.9619 on their own Seq rule. Trained on station 1 and tested on station 2, "
            "macro F1 0.9957; trained on station 2 and tested on station 1, 0.903, the weak direction already seen above. "
            "Those six change nothing here (within 0.0003 on every split). TTL is worth 0.11 to 0.12 on four of "
            "the five splits; it may describe how this testbed's traffic was made rather than the attacks, which these "
            "splits cannot separate. On another 5G testbed, NetsLab-5GORAN-IDD (Zenodo 18923275, CC BY 4.0), scored "
            "without retraining through a fixed map of its Zeek fields to the Argus inputs, a model of this recipe "
            "trained on the inputs both corpora share reaches a macro F1 of 0.18 on the classes they share (as Benign "
            "against any attack, an attack-class F1 of 0.55 at accuracy 0.45): it does not carry to another network class by class."
            " COPIES ACROSS THE SPLIT (6 December 2026). A pre-registered count "
            "(references/telecom-nidd-hub-copies-preregistration.md) finds that 150,505 of the 233,591 test rows "
            "(64.4 percent) have an exact copy, inputs and label, among the rows this model was fitted on, nearly "
            "every row of SYNScan, UDPFlood and UDPScan among them; on the 83,086 rows without one its macro-F1 is "
            "0.9812 (95 percent interval 0.9727 to 0.9890) against 0.9972 on all of them "
            "(docs/measurements/telecom-nidd-hub-copies-2026-12-06.json)."
        ),
    ),
    #: Telecom's T1 tier, added in Round 33. Until then `runs_encrypted=True` held on five specs and
    #: none of them was telecom, so this was the only use case with no encrypted tier - which meant
    #: the standing per-industry question about the private-inference artifact class had no artifact
    #: to judge here, and `references/model-choice-vs-2026-practice.md` answered a model-quality
    #: question in its place.
    #:
    #: PUBLISHED SINCE ROUND 86, on the owner's decision of 2026-11-13. Until then `hf_repo=None` and the weights
    #: were only bundled, following `genomics.prs`, on the reasoning that 64 parameters need no pinned revision;
    #: it left the one student the page could not re-score from a pinned graph. Its graph is built from its own
    #: weights.json (`qsh.models.linear_onnx`), not refitted, and the page re-scores it on the 600 held-out rows like
    #: every other student. The encrypted tier still reads the bundled copy of weights.json, which
    #: `tests/test_r86_linear_student_graph.py` holds byte-identical to the published file.
    #:
    #: `runs_encrypted=True` is true of the MODEL: `clientCompute.runEncryptedTelecomStudent`
    #: evaluates these 8 dot products under real CKKS in the tab, masks the scores, and takes the
    #: argmax in a garbled circuit on additive shares of the masked scores (since 2026-11-23, the
    #: owner's choice; the run log's `encrypted_argmax_location` says so). Until then all 8 scores
    #: were decrypted and the maximum taken in the clear, which the published weights file's note
    #: still describes. Raw scores of a linear model would let a key holder recover it with about as
    #: many queries as it has parameters per class (Tramer et al., USENIX Security 2016), which is
    #: what the 2PC argmax releases less of.
    ModelSpec(
        usecase="telecom_ids",
        tier="t1_crypto",
        key="telecom_ids.student",
        label="CKKS-linear IDS student (8 classes)",
        architecture="multinomial logistic regression, 8x7 + 8, distilled from the forest on soft targets",
        params=64,
        dataset=DS_QKD_ATTACK_SYNTH,
        metric=M_QML_IDS,
        runs_encrypted=True,
        artifacts=_STUDENT_ARTIFACTS,
        hf_repo="qsh-telecom-ids-ckks-student",
        eval_split="the held-out quarter of the seed-42 stratified split, whole",
        notes=(
            "Distilled from the random forest published as telecom_ids.qml, from its PROBABILITIES, "
            "not its argmax: on 8 classes the argmax "
            "discards exactly the minority-class signal macro F1 is computed from, and hard-label "
            "distillation is a defect this project has already made once. Read n_classes_predicted "
            "before macro_f1 - a linear student that stops emitting a class scores 0 on it by "
            "construction, which reads as poor discrimination rather than an absent output. "
            "Under CKKS the page evaluates the 8 dot products on the encrypted row, masks the scores, and takes the "
            "argmax in a garbled circuit on additive shares of the masked scores (since 2026-11-23; until then all 8 "
            "scores were decrypted and the argmax taken in the clear); its "
            "held-out check on 600 rows decrypts all eight scores to compare them with plaintext. A "
            "linear model's raw scores would let a key holder recover it with about as many queries as it has "
            "parameters per class (Tramer et al., USENIX Security 2016), which the 2PC argmax releases less of. The ONNX "
            "graph is built from weights.json (qsh.models.linear_onnx), not refitted, so the page's plaintext "
            "re-score and its encrypted tier evaluate the same model."),
    ),
    #: 5G-NIDD's two base stations, federated (Round 86, batch 6; the owner's choices of 2026-11-26: the federation, then
    #: the page and the Hub). Pre-registered in `references/telecom-nidd-federated-preregistration.md`, trained by
    #: `scripts/train/telecom_nidd_federated.py`, exported by `scripts/export_nidd_federated.py`: its weights.json and a
    #: graph built from it (`qsh.models.linear_onnx`, with the clip the inputs carry). After the telecom student, so the
    #: page's default model does not move.
    ModelSpec(
        usecase="telecom_ids",
        tier="t1_crypto",
        key="telecom_ids.nidd_federated",
        label="Federated 5G-NIDD detector",
        architecture=("multinomial logistic regression, 9x36 + 9, on 36 standardised and clipped flow features, trained "
                      "by FedAvg across the corpus's two base stations under pairwise masks"),
        params=333,
        dataset=DS_5G_NIDD,
        metric=M_NIDD_FED,
        runs_encrypted=True,
        artifacts=_STUDENT_ARTIFACTS,
        hf_repo="qsh-telecom-5g-nidd-federated-ckks",
        eval_split=("the 5G-NIDD linear student's 2,048 held-out flows, a class-stratified draw from the seed-42 test split, "
                    "each named by its base station"),
        notes=(
            "FEDERATED, NOT DISTILLED. The corpus's two base-station files are two clients: each round, each runs 20 "
            "L-BFGS-B iterations on its own training flows from the global model, and the aggregator sums their "
            "parameters, weighted by their shares of the training flows and masked with pairwise masks, for 40 rounds. "
            "Each pair agreed its masks' seeds by X25519, the page's secure aggregation when this model was trained; since "
            "2026-12-19 the page agrees them by ML-KEM-768 and X25519 together. The penalty and the temperature were "
            "chosen from masked sums of the stations' validation losses. The stations exchanged their row counts and each "
            "feature's mean and deviation in the clear, to standardise alike. "
            "THE PRE-REGISTERED COMPARISON IT DOES NOT WIN. By the mean of the two stations' test macro F1, station 1's own "
            "model scores 0.985, pooling 0.974, this model 0.971 and station 2's own 0.959: station 1's model carries to "
            "station 2's flows while station 2's does not carry back (SYNFlood 0.83 on station 1's flows), and one linear "
            "model trained on both sits between them. It is 0.003 below pooling. "
            "Under CKKS in the browser, on the 2,048 held-out flows, the largest logit error is about 2e-7 and no decision "
            "changes; all 9 scores are decrypted and the argmax is taken in the clear. "
            "LIMITS: with two stations each can compute the other's update from the global model and its own, so the masks "
            "hide the updates from the aggregator only; X25519 is not post-quantum; one process played both stations and "
            "the aggregator, offline and once; no differential privacy is applied; the published model's split is "
            "random, so a station's test flows share attack sessions with its training flows; the time split below orders "
            "them, and only the cross-station test holds whole capture files out. "
            "UNDER A TIME SPLIT IN EACH CAPTURE FILE (27 November 2026, pre-registered before any fit in "
            "references/telecom-nidd-clean-protocols-preregistration.md). The same federation, each station on its own "
            "time-ordered parts (the first 70 percent of each capture file's rows of each class to train, the last 15 "
            "percent to test), scores 0.9860 by the mean of the stations' macro F1, within 0.007 of one linear model "
            "trained on both (0.9867); without the six identifier-like columns Hameed and Ibrahim flag that are inputs "
            "here (sHops, dHops, sVid, dVid, SrcTCPBase, DstTCPBase) 0.9698, and without TTL as well 0.8640; "
            "every masked message cancelled. The linear model refitted on that split, without the six columns, agrees "
            "with its plaintext under CKKS on 2,048 of its test flows (no decision changes; largest logit error 2.2e-7). "
            "Trained on station 2 and tested on station 1, the linear model on all 36 inputs scores a macro F1 of 0.935 "
            "(0.946 without the six); on "
            "NetsLab-5GORAN-IDD, scored without retraining on the classes both corpora share, 0.26."
            " COPIES ACROSS THE SPLIT (6 December 2026). A pre-registered count "
            "(references/telecom-nidd-hub-copies-preregistration.md) finds that 151,427 of the 233,591 test rows "
            "(64.8 percent) have an exact copy, inputs and label, among the rows this model was fitted on, nearly "
            "every row of SYNScan, UDPFlood and UDPScan among them; on the 82,164 rows without one its FLamby metric "
            "is 0.9295 (95 percent interval 0.9157 to 0.9417) against 0.9708 on all of them "
            "(docs/measurements/telecom-nidd-hub-copies-2026-12-06.json)."),
    ),
)


# --------------------------------------------------------------------------- #
#  Achieved metrics (machine-written; never hand-edited)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _achieved() -> dict:
    """Load ``models/metrics.json``. Absent file => nothing has been trained yet, which is a valid state."""
    try:
        with open(METRICS_PATH) as f:
            return json.load(f)
    except FileNotFoundError:
        return {}
    except json.JSONDecodeError as exc:  # a corrupt file must be loud, not silently empty
        raise RuntimeError(f"{METRICS_PATH} is not valid JSON: {exc}") from exc


def specs() -> tuple[ModelSpec, ...]:
    """Every registered model spec, with any recorded HF revision applied."""
    recorded = _achieved()
    out = []
    for s in _SPECS:
        entry = recorded.get(s.key, {})
        rev = entry.get("hf_revision")
        stale = entry.get("hf_revision_invalidated_by_retrain")
        if rev:
            out.append(replace(s, hf_revision=rev))
        elif stale:
            out.append(replace(s, hf_revision_stale=stale))
        else:
            out.append(s)
    return tuple(out)


def get(key: str) -> ModelSpec:
    for s in specs():
        if s.key == key:
            return s
    raise KeyError(f"unknown model key: {key!r}")


def for_usecase(usecase: str, tier: str | None = None) -> tuple[ModelSpec, ...]:
    return tuple(s for s in specs() if s.usecase == usecase and (tier is None or s.tier == tier))


def achieved(key: str) -> dict | None:
    """The measured metrics for ``key`` from the last training run, or ``None`` if never trained."""
    return _achieved().get(key)


#: Where each model's committed artefacts live, relative to the repo root. Defined here rather than
#: in scripts/publish_hf.py because the registry needs it too -- it reads each export report to learn
#: whether the graph is browser-runnable -- and two copies would drift on the first new model.
ARTIFACT_DIRS: dict[str, str] = {
    "finance_aml.gbm": "models/finance_aml_gbm",
    "finance_aml.mlp_large": "models/finance_aml_mlp_large",
    "finance_aml.gnn_compact": "models/finance_aml_gnn_compact",
    "finance_aml.gnn": "models/finance_aml_gnn",
    "finance_aml.gnn_causal": "models/finance_aml_gnn_causal",
    "medical_fl.resnet18": "models/medical_breastmnist_resnet18",
    "medical_fl.resnet50": "models/medical_breastmnist_resnet50",
    "genomics.prs": "models/genomics_prs",
    "satellite_comms.telemanom": "models/satellite_telemanom",
    "satellite_comms.opssat": "models/satellite_opssat",
    "satellite_comms.opssat_student": "models/satellite_opssat_student",
    "telecom_ids.qml": "models/telecom_qml_ids",
    "telecom_ids.nidd": "models/telecom_nidd",
    "telecom_ids.student": "models/telecom_ids_student",
    "finance_aml.student": "models/finance_aml_student",
    "medical_fl.student": "models/medical_breastmnist_student",   # already on disk from training
    "medical_fl.square_student": "models/medical_breastmnist_square_student",
    "medical_fl.encoder_square_head": "models/medical_breastmnist_encoder_square_head",
    "medical_fl.nodule3d_square_student": "models/medical_lidc_nodule3d_square_student",
    "medical_fl.cxr_fedavg": "models/medical_cxr14_fedavg_resnet18",
    "satellite_comms.student": "models/satellite_telemanom_student",
    "telecom_ids.nidd_federated": "models/telecom_nidd_federated",
}


#: What each of seven published students' weights.json is, in the words a licence's change notice asks for (Round 86, batch
#: 36; the owner's choice of 2026-12-06, after the Hub review of 2026-12-05). The large MLP's, the compact GNN's and the
#: federated model's files carried their training data's licence, link and credit, and these seven carried none, although each
#: travels alone, to the Hub and out of it. `weights_file_licence` draws the rest from the model's DatasetSpec, so the file
#: and its card cannot disagree on the credit; every writer of one of these files adds it, and a test holds the shipped seven.
WEIGHTS_FILE_NOTES: dict[str, str] = {
    "medical_fl.student": (
        "Not data: the weights of a CNN student this project distilled from its ResNet-18 teacher on BreastMNIST's training "
        "images (the model card says how). No image ships in this file."),
    "medical_fl.square_student": (
        "Not data: the weights of a square-activation CNN student this project distilled from its ResNet-18 teacher on "
        "BreastMNIST's training images, its batch normalisation folded into the convolution (the model card says how). No "
        "image ships in this file."),
    "medical_fl.encoder_square_head": (
        "Not data: a square head's weights and the centre and scale of its 128 inputs, which this project fitted on the "
        "latents its encoder (onnx/encoder.onnx, not in this file) gives BreastMNIST's training images. That encoder was also "
        "fitted, without labels, on images of BUS-UCLM, BUSI_WHU, Breast Ultrasound Image (Rodrigues) and BUS-BRA, all "
        "under CC BY 4.0 and credited in the model card. No image ships in this file."),
    "medical_fl.nodule3d_square_student": (
        "Not data: the weights of a square-activation 3D CNN student this project distilled from an unpublished teacher on "
        "28 x 28 x 28 nodule crops from LIDC-IDRI's training patients, with its Platt scaling and threshold (the model card "
        "says how). No crop ships in this file."),
    "satellite_comms.opssat_student": (
        "Not data: a logistic student this project distilled from its published teacher on OPS-SAT-AD's training segments, "
        "with its inputs' standardisation statistics (the model card says how). No telemetry ships in this file."),
    # The finance student, replaced on the page by F7b's square network on 2026-11-25 and still published (the owner's choice
    # of 2026-12-06, the seventh file).
    "finance_aml.student": (
        "Not data: a logistic student this project distilled from its gradient-boosting teacher on AMLworld HI-Small's fit "
        "window, with its inputs' standardisation statistics (the model card says how). No transaction ships in this file."),
    "satellite_comms.student": (
        "Not data: a linear next-step forecaster this project fitted on ESA-ADB Mission1's lightweight channels 41 to 46, with "
        "the channels' standardisation statistics and Telemanom's thresholding settings (the model card says how). No "
        "telemetry ships in this file."),
}

_LICENCE_URLS = {
    "CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/",
    "CC-BY-3.0": "https://creativecommons.org/licenses/by/3.0/",
    "CC-BY-3.0-IGO": "https://creativecommons.org/licenses/by/3.0/igo/",
    "CDLA-Sharing-1.0": "https://cdla.dev/sharing-1-0/",
}


def weights_file_licence(key: str) -> dict[str, str]:
    """The licence fields a published student's weights.json carries: its training data's licence, link and credit, and
    what the file is (``WEIGHTS_FILE_NOTES``). Empty for a model this does not cover, so a writer can call it for any key."""
    if key not in WEIGHTS_FILE_NOTES:
        return {}
    ds = get(key).dataset
    if not ds.attribution:
        raise ValueError(f"{key}: its dataset carries no attribution to put in the weights file")
    return {"licence": ds.licence, "licence_url": _LICENCE_URLS[ds.licence.split()[0]], "attribution": ds.attribution,
            "modifications": WEIGHTS_FILE_NOTES[key]}

#: Repo root, so ARTIFACT_DIRS resolves regardless of the caller's working directory.
_REPO_ROOT = Path(__file__).resolve().parents[3]


def _export_report(key: str) -> dict:
    """The committed export report for a model key, or {} when it was never exported."""
    import json

    directory = ARTIFACT_DIRS.get(key)
    if not directory:
        return {}
    path = _REPO_ROOT / directory / "export_report.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception:                                  # noqa: BLE001 - a malformed report is not fatal
        return {}


def _onnx_domains(key: str) -> list[str]:
    return list(_export_report(key).get("onnx_domains") or [])


def _artifact_exists(key: str, path: str) -> bool:
    """Whether the export actually produced this artefact.

    ``_ONNX_PAIR`` declares an int8 graph for every model, but int8 is genuinely absent for two
    classes: tree ensembles and ai.onnx.ml linear models keep their parameters in node attributes,
    so there is nothing to quantise, and a graph can be built, measured and then withheld for
    missing the numeric gate. Advertising a file that was never written sends the browser to a
    404 -- or worse, past the graph assertion with the wrong name.
    """
    report = _export_report(key)
    if not report:
        return True          # unexported: nothing measured either way, so do not over-claim absence
    if path.endswith("model_int8.onnx"):
        return bool(report.get("int8_path"))
    return True


def _browser_runnable(key: str, precision: str = "fp32") -> bool:
    """Whether ORT Web can execute this model's graph at the given precision.

    RECORDED AS PROVENANCE, NOT AS A GATE. `browserModels()` in the frontend deliberately does not
    consult this: the flag was built on a diagnosis that was retracted, in which unsupported
    operators were blamed for what turned out to be the JSEP build being imported unconditionally on
    a machine with no GPU adapter.

    This docstring used to claim that "the int8 Telemanom graph loads in 0.03 s under Python ORT and
    never finishes session creation in a browser, because MatMulInteger + DynamicQuantizeLinear
    alongside LSTM is not viable in ORT Web". That is false, and it is the same retracted diagnosis
    wearing a specific number. Round 21 measured it: `satellite_comms.telemanom` serves exactly that
    int8 graph to the browser, and it creates a session and runs a 1x250x6 forecast on the WebGPU
    execution provider in 153 ms. Deleting the claim rather than softening it, because a confident
    measurement that was never re-measured is how it survived three rounds.

    `int8_browser_runnable` is written by no exporter, so this returns False for every int8 artefact.
    That is honest for an unmeasured property and harmless while nothing gates on it.
    """
    report = _export_report(key)
    field = "browser_runnable" if precision != "int8" else "int8_browser_runnable"
    return bool(report.get(field, False))


def _hub_file_hashes(key: str, revision: str | None) -> dict[str, str]:
    """The recorded digests of the files the browser fetches, for this revision only."""
    path = METRICS_PATH.parent / "hub_file_hashes.json"
    if not revision or not path.exists():
        return {}
    entry = json.loads(path.read_text(encoding="utf-8")).get(key) or {}
    return entry.get("files", {}) if entry.get("revision") == revision else {}


def frontend_models() -> dict:
    """The registry subset the SPA needs, so no model id, URL, baseline or metric is hard-coded in TS.

    ``achieved`` is ``None`` for anything not yet trained; the UI must render that as "not trained"
    rather than substituting a baseline or a placeholder number.
    """
    out: dict[str, list] = {}
    for s in specs():
        out.setdefault(s.usecase, []).append({
            "key": s.key,
            "tier": s.tier,
            "label": s.label,
            "architecture": s.architecture,
            "params": s.params,
            "runs_encrypted": s.runs_encrypted,
            "eval_sample_reason": s.eval_sample_reason or None,
            "eval_split": s.eval_split or None,
            "hf_repo_id": s.hf_repo_id,
            "hf_revision": s.hf_revision,
            "hf_revision_stale": s.hf_revision_stale,
            "pin_withdrawn_reason": s.pin_withdrawn_reason or None,
            # What each file fetched from the Hub must hash to, at this pin (Round 86). The browser refuses a file with no
            # entry, so a pin that moved without `scripts/pin_hub_hashes.py` shows up as a refusal and as a failed test.
            "file_sha256": _hub_file_hashes(s.key, s.hf_revision),
            # Why no int8 graph is served, from the export report (Round 86, fact-check C8). The card printed
            # `export.int8_agreement 0.9615` beside `export.int8_bytes 0` and never said the graph was built,
            # measured and withheld at the gate; the record keeps the figures, the report keeps the reason.
            "int8_withheld_reason": _export_report(s.key).get("int8_skipped_reason") or None,
            # Whether ONNX Runtime Web can execute this graph at all. A tree ensemble is
            # ai.onnx.ml (TreeEnsembleClassifier), a domain ORT Web does not implement, so it is
            # not browser-runnable at any size. Exported so the browser can decline BEFORE
            # downloading megabytes and then hanging in session creation, which is how this was
            # discovered.
            "browser_runnable": _browser_runnable(s.key),
            "onnx_domains": _onnx_domains(s.key),
            # Only artefacts the export actually wrote. A declared-but-absent int8 graph used to
            # reach the browser, which prefers int8, and the fetch then named a file that does not
            # exist in the repo.
            "artifacts": [
                {"path": a.path, "fmt": a.fmt, "precision": a.precision, "serves": a.serves,
                 # Per-artifact, because a model can be browser-runnable at fp32 and not at int8.
                 "browser_runnable": (_browser_runnable(s.key, a.precision)
                                      if a.fmt == "onnx" else False)}
                for a in s.artifacts if _artifact_exists(s.key, a.path)
            ],
            "dataset": {
                "name": s.dataset.name,
                "licence": s.dataset.licence,
                "url": s.dataset.url,
                "publishable": s.dataset.publishable,
                # Exported because a CC BY credit that never leaves Python discharges nothing. Four
                # of these corpora are CC BY and the page showed a licence string with no author.
                "attribution": s.dataset.attribution,
            },
            "metric": {
                "name": s.metric.name,
                "display": s.metric.display,
                "baseline": s.metric.baseline,
                "baseline_source": s.metric.baseline_source,
                "ceiling": s.metric.ceiling,
                "ceiling_source": s.metric.ceiling_source,
                "companion": s.metric.companion,
                # Hand-listed, so a new MetricSpec field reaches the browser only when someone adds
                # it here. `comparison_caveat` was added in Round 55 and the first export silently
                # omitted it - the gate caught it, but note the shape: adding a dataclass field is
                # not the same act as exporting it, and nothing about the former implies the latter.
                "comparison_caveat": s.metric.comparison_caveat,
            },
            "achieved": achieved(s.key),
            "notes": s.notes,
        })
    return out
