# Datasets and model sources - licences, attribution, and what may be published

Four different things carry four different licences, and conflating them is how a project ends up
redistributing something it may not:

1. **Training corpora** - large, fetched on demand, never committed and never redistributed whole;
   small slices of some ship as evaluation samples and overlays (sections 2b and 4).
2. **Bundled demo samples** - small, committed under `data/` and `web/public/data/`, so tests and the
   public demo run offline.
3. **Trained model weights** - derived artefacts, published to the Hugging Face Hub *only* when the
   training corpus's licence permits it.
4. **Bundled reference PDFs** - third-party papers committed under `references/` and redistributed
   verbatim to anyone who clones. Section 8.

Bucket 4 was added in Round 45, and its absence was not a missing row. It was a **structural blind
spot**: `references/` held 11 tracked PDFs totalling 14.5 MB - the largest single redistribution
category in the repository, about 45% of everything tracked - and none of the three buckets above
covered "a third-party document we hand out unchanged". The file whose stated job is *what may be
published* had never had them in scope, so nothing was wrong in it; the question had simply never
been asked here.

The project's own code is Apache-2.0. Everything below keeps its own licence.

**Re-verified 2026-10-25 (Round 70), each at its source of record, and none has changed:**
- WDBC is CC BY 4.0 (UCI, DOI 10.24432/C5DW2B).
- OPS-SAT-AD is CC BY 4.0 (Zenodo). Read again on 2026-10-31, its two versions are different files.
  This project uses **version 1**, record 12588359 (doi:10.5281/zenodo.12588359, published
  2024-06-29), the record the dataset's own README cites: the loader fetches its `dataset.csv`
  (`qsh.models.datasets.OPSSAT_FETCH`), and the local copy matches that file's MD5,
  `c12fb83863afa4463dec07303a20bb14` (507,568 B). The concept DOI 10.5281/zenodo.12588358 now
  resolves to **version 2**, record 15108715 (created 2025-03-30), whose `dataset.csv` (507,550 B)
  and `segments.csv` (18,987,091 B, against version 1's 17,970,946 B) are different files, and which
  adds a `LICENSE` file, *"MIT License for OPS-SAT Dataset"*, "Copyright (c) 2024 KP Labs", granting
  rights to *"this software, data and associated documentation files"*. Both records' metadata state
  CC BY 4.0. Nothing here ships version 2's files, so its MIT notice does not bind them; every file here
  credits version 1's record, which is the version whose rows it ships (section 2c).
- The ESA Anomaly Dataset is CC BY 3.0 IGO (Zenodo).
- AMLworld is CDLA-Sharing-1.0 (Kaggle, version 8, updated 2025-07-08).
- PaySim is CC BY-SA 4.0 (Kaggle).
- 5G-NIDD is CC BY 4.0, with open access (Fairdata Metax, modified 2025-08-14).
- gnomAD is CC0, and its attribution is requested, not required; its terms also bind users not to
  attempt to re-identify participants.
- MedMNIST BreastMNIST stays Unresolved, for the upstream reason given below.

Checked again at each source on 2026-10-30: the same licences hold. That check also found that
CSE-CIC-IDS2018's own page grants redistribution (section 3) and that the NASA SMAP/MSL sample has
no grant at any source (section 2, which records its removal). Section 2c lists what each licence
asks of a shipped file and where the file carries it.

Checked again at each source on 2026-11-22, through each repository of record's own interface:
Zenodo's records of OPS-SAT-AD (both versions, with the sizes and MD5s above), ESA-ADB (both versions),
PANNs and MedMNIST+; Fairdata's Metax record of 5G-NIDD; UCI's pages of WDBC and Heart Disease;
PhysioNet's pages of the 2016 Challenge and CirCor; Kaggle's Croissant metadata of AMLworld and
PaySim; the PGS Catalog's REST record of PGS000072; gnomAD's terms, in the source of its browser's
terms page; and the Hub cards of the Agentic AI panel's models and of the eighteen repos published that day.
The same licences hold. What had gone stale was this file's own bookkeeping, corrected where it
stood: the count of published repos (section 4), HEonGPU's upstream (section 6a), the MCP
filesystem server's locked version (section 6) and two line numbers (section 8).

`src/qsh/models/registry.py` is the machine-readable version of this file: each model spec carries
its dataset, licence, source URL, the date the licence text was last read, and a `publishable` flag
that `scripts/publish_hf.py` enforces. The script **refuses** to create a public repo when that flag
is false, because the Hub's public grant is *"perpetual, irrevocable, worldwide, royalty-free,
non-exclusive"* - a licensing mistake there cannot be undone.

---

## 1. Training corpora (fetched on demand; the full corpora are never redistributed)

| Vertical | Corpus | Licence | Weights publishable? | Notes |
|---|---|---|---|---|
| **Finance** | [IBM AMLworld HI-Small](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml) - 5,078,345 transactions, 5,177 laundering (1 in 981); **synthetic** | **CDLA-Sharing-1.0** | **Yes** | **AMLworld is synthetic, like PaySim.** IBM's own README: *"The data is generated using a multi-agent virtual world model... Everything is synthetic"*, and the NeurIPS 2023 D&B paper is *Realistic Synthetic Financial Transactions for Anti-Money Laundering Models*. It is the training corpus because it is calibrated to real transaction statistics **and** its licence permits publishing derived weights - not because it is real. No real laundering-labelled corpus under a permissive licence was found (2026-11-22): Elliptic and Elliptic2 are CC BY-NC-ND 4.0, and the one real bank set found is GPL-3.0 with differentially private PCA features (arXiv:2507.08835); section 7 lists what was checked. CDLA-Sharing section 1.11 defines *Results* as the outputs of Computational Use, and section 3.5 states *"This Agreement imposes no obligations or restrictions on Your Use or Publication of Results."* Trained weights are Results; the ShareAlike reciprocity attaches to redistributing the **Data**, and this repository does redistribute Data: the evaluation samples in all six finance Hub repos (8,192 rows in the booster's, the student's and the large MLP's; 16 transactions with their neighbourhoods in the three GNNs') and in git (section 4), and `web/public/data/finance/real_2d.json` (section 2b). Those computed-feature rows are Enhanced Data, so CDLA-Sharing-1.0 binds them: the same unmodified agreement (sections 3.1(a) and 3.3), prominent notices on the changed files (3.1(b)), preserved credit (3.1(c)), and the agreement's text, name or a link (3.3). Section 2c says where each file carries them. Test-fixture feature rows (`fixtures.npy`) are git-ignored and excluded from every upload. |
| **Medical** | [MedMNIST v2 BreastMNIST](https://medmnist.com/) - 780 breast-ultrasound images | **CC BY 4.0 asserted by MedMNIST; the BUSI authors publish no licence** | **Yes, by decision (2026-10-26)** | Attribution: MedMNIST v2, Yang et al., *Scientific Data* 10:41 (2023), and MedMNIST v1, Yang, Shi and Ni, IEEE ISBI 2021 - MedMNIST asks for both - plus the BUSI source paper below. MedMNIST also states that its data is not for clinical use. **Because the test split ships in five public Hub repos (the ResNet-18's and the ResNet-50's at $`28 \times 28`$, the CKKS student's and the square student's at $`14 \times 14`$, and the client encoder's at $`28 \times 28`$; `eval_split` in `src/qsh/models/registry.py`) and in git, no file in this repository may say BreastMNIST cannot be redistributed**. **Checked again 2026-10-26, at every source the BUSI authors publish.** The host page asks only for a citation in every capture from 2021 to 2026; the article's supplements hold the Baheya Hospital ethics committee's approval to publish the dataset publicly and the waiver of consent, and no licence; the authors made no repository deposit; and every Kaggle mirror carries a licence its uploader chose, none of them an author. So the data was released publicly with no terms, and the only licence anyone states is MedMNIST's own CC BY 4.0. The Hugging Face repos that ship it (three then, five now) stay public on that basis, by decision. Unlike CIC-IDS2017 (declined) and ImageNet (dropped), whose providers state conflicting or restrictive terms, BUSI's state none. **Checked 2026-08-10 and downgraded.** MedMNIST licenses itself CC BY 4.0, but BreastMNIST is a resize of BUSI (Al-Dhabyani et al., *Data in Brief* 28:104863, 2020), where the CC BY attaches to the ARTICLE - PMC states no separate data licence, and the dataset host asks only "If you use this dataset, please cite". A citation request is not a grant. Same ambiguity class as CIC-IDS2017 (declined) and ImageNet (dropped); unresolved rather than disproven, and recorded because three HF repos shipped on it then. Separately, BUSI is contaminated - see `registry.py` `DS_BREASTMNIST` for the measured train/test duplicate with contradictory labels. |
| **Medical (second model)** | [MedMNIST v2 BreastMNIST](https://medmnist.com/) | **CC BY 4.0 asserted by MedMNIST; the BUSI authors publish no licence** | **Yes, by decision (2026-10-26)** | **Corrected Round 55.** This cell read a flat "CC BY 4.0 / Yes" while saying in its own next clause that it is "the same corpus as the ResNet-18 row above" - and that row was downgraded on 2026-08-10 with the reasoning spelled out. The downgrade reached the registry and one of the four places that state this licence; the row that names itself a duplicate of the downgraded one was not among them. See the row above for the full argument: the CC BY on BUSI attaches to the ARTICLE, and a citation request is not a grant. The same corpus as the ResNet-18 row above, deliberately: `medical_fl.resnet50` exists to reproduce a published comparison, and a comparison on different data is not one. Both are scored on the identical 156-image official test split, which ships whole in each model's own HF repo. **Camelyon17-WILDS was removed in Round 20**, along with the `medical_fl.densenet` spec that named it: there was no loader, no `wilds` dependency, no training script and no artefact directory, and the card advertised a Hugging Face repo that did not exist. A planned dataset with no code path is a claim, not a plan. |
| **Genomics** | [PGS Catalog](https://www.pgscatalog.org/downloads/) scoring files [PGS000783](https://www.pgscatalog.org/score/PGS000783/) (`CC_Breast_IV`, 162 variants, Kachuri et al. 2020 - **the active score** since Round 86's batch 6, the owner's choice of 2026-11-26), [PGS000072](https://www.pgscatalog.org/score/PGS000072/) (`CC_Breast`, 187 variants, Graff et al. 2021 - retired, the score from Round 84) and [PGS000001](https://www.pgscatalog.org/score/PGS000001/) (alias `PRS77_BC`, 77 SNPs, Mavaddat et al. 2015 - retired) + [1000 Genomes phase 3](https://www.internationalgenome.org/) via the Ensembl REST API | **PGS000783: CC BY 3.0 IGO** (its publication's article page, which asks for credit to the World Health Organization; PGS000072's is CC BY 4.0); 1000 Genomes: no licence instrument | **Weights: yes, with the credit** (no Hub repo; they ship with the page). Genotypes: no | See section 4. The score's publication is Kachuri L et al., *Pan-cancer analysis demonstrates that integrating polygenic risk scores with modifiable risk factors improves risk prediction*, Nat Commun 11:6084 (2020), doi:10.1038/s41467-020-19600-4, CC BY 3.0 IGO (the publisher's article page, read 2026-11-26; Crossref's metadata records CC BY 4.0, which the article page does not). Its weights are $`\beta / \mathrm{SE}`$ from the Breast Cancer Association Consortium's meta-analysis, Michailidou K et al., *Association analysis identifies 65 new breast cancer risk loci*, Nature 551:92-94 (2017), doi:10.1038/nature24284, which the page credits. The PGS Catalog asks to be cited as Lambert, Wingfield et al., *Enhancing the Polygenic Score Catalog with tools for score calculation and ancestry normalization*, Nat Genet 56:1989-1994 (2024), doi:10.1038/s41588-024-01937-x (the citation its REST `/rest/info` names, read 2026-10-31). |
| **Medical (full deployment's CNN path)** | [MedMNIST v2 BreastMNIST](https://medmnist.com/) | **CC BY 4.0 asserted by MedMNIST; the BUSI authors publish no licence** | **Yes, by decision (2026-10-26)** | The full deployment's medical CNN path (`src/qsh/usecases/medical_fl/`, `src/qsh/data/loaders.py`), read from `benchmark.medical_cnn` and downloaded at image build in `docker/Dockerfile.api`: the same corpus and terms as the two rows above. Until Round 86 this path defaulted to PneumoniaMNIST (CC BY 4.0; Kermany et al., *Cell* 172(5):1122-1131, 2018), a different subset from every model's, and the image baked that; nothing uses PneumoniaMNIST now. |
| **Medical (pretraining)** | **none** - the published weights are trained from random initialisation | n/a | **Yes** | `scripts/train/medical_breastmnist.py`, whose default is random initialisation at both the command line and `build_resnet()` (the function defaulted to `IMAGENET1K_V1` until Round 86, and this cell named a `--from-scratch` flag that does not exist). `--pretrained` is for local experiments: its weights carry the unresolved ImageNet redistribution question, and `publish_hf.py` refuses any model whose manifest records a pretrained source. `models/metrics.json` records `transfer_learning: none`, so no ImageNet term attaches to the published artefact. |
| **Medical (chest X-ray federation, offline)** | [NIH ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC), 112,120 frontal radiographs of 30,805 patients; the Effusion label | **No restrictions on use; attribution asked**: a link to the NIH download site, a citation of Wang et al., CVPR 2017, and an acknowledgement of the NIH Clinical Center as the data provider | **Yes, with that attribution.** The FedAvg ResNet-18 is exported (`scripts/train/export_cxr_fedavg.py`) and checked before any upload (`scripts/data/check_cxr_preupload.py`, `docs/measurements/cxr-preupload-2026-11-14.json`); it is public on the Hub as `Daemons-Q/qsh-medical-cxr14-fedavg-resnet18` since 2026-11-15, the owner's decision, its card and its 16-film sample carrying NIH's credit | Round 86: `scripts/data/prepare_nih_cxr.py` and `scripts/train/medical_cxr_fl.py`. Sixteen films of the official test split, resized to 224 px, are committed as the model's evaluation sample (`models/medical_cxr14_fedavg_resnet18/eval_sample.json`, with NIH's credit and the CVPR 2017 citation in the file); nothing else derived from an image is: `docs/measurements/cxr-fl-2026-11-14.json` and `web/public/data/medical/cxr_fl.json` hold aggregate figures only, with the attribution in their `attribution` field. The terms are NIH's own: Q04 of `FAQ_CHESTXRAY.pdf` in the NIH Box folder, read in Box's viewer on 2026-11-14 (nothing downloaded), says the usage of the data set is unrestricted and asks for a link to the download site, an acknowledgement of the NIH Clinical Center and a citation of the CVPR 2017 paper; `README_CHESTXRAY.pdf` asks for the citation. (This line said the Box README had not been opened and the terms came from Google Cloud's reproduction of it, until both were read at NIH.) The labels were mined from the radiology reports by natural-language processing and carry known errors (references/chest-xray-fl-prior-work.md). |
| **Medical (heart-sound federation, offline)** | [PhysioNet/CinC Challenge 2016](https://physionet.org/content/challenge-2016/1.0.0/), version 1.0.0: the six training databases a to f, 3,240 recordings at 2 kHz labelled normal or abnormal | **Open Data Commons Attribution License v1.0** | **Yes, with the attribution** (none published yet; a Hub upload is the owner's decision) | Round 86: `scripts/data/prepare_physionet2016.py` and `scripts/train/medical_pcg_fl.py`. ODC-By 1.0 licenses the database and says it does not cover the database's contents, the individual recordings; nothing derived from a recording is committed, and `docs/measurements/pcg-fl-2026-11-14.json` and `web/public/data/medical/pcg_fl.json` hold aggregate figures only, with the licence, its link and the credit in their `attribution` field: the citation PhysioNet asks for (Liu et al., Physiol Meas 37(12):2181-2213, 2016) and its platform citation (Pollard et al., Nature Health, 2026). The training-recording count differs between sources: 3,240 in the released REFERENCE files, 3,126 and 3,125 on the PhysioNet page, 3,153 in the CinC 2016 paper's Table 1; the files are what was used. |
| **Medical (murmur detection under DP, offline)** | [The CirCor DigiScope Phonocardiogram Dataset](https://physionet.org/content/circor-heart-sound/1.0.3/), version 1.0.3 (doi:10.13026/tshs-mw03): the public training set, 3,163 recordings of 942 patient IDs at 4 kHz, murmur present, absent or unknown per patient | **Open Data Commons Attribution License v1.0** | **Yes, with the attribution** (nothing published) | Round 86: `scripts/data/prepare_circor.py` (resampled to 2 kHz, band-passed, standardised; a person column joins the 140 patient IDs that name each other through Additional ID, 70 people seen in both campaigns) and `scripts/train/medical_murmur_dp.py`, `medical_murmur_dp_search.py` and `medical_murmur_dp_objpert.py`. ODC-By 1.0 licenses the database, not its contents; nothing derived from a recording is committed, and `docs/measurements/murmur-dp-2026-11-14.json` and `web/public/data/medical/murmur_dp.json` hold aggregate figures only, with the credit PhysioNet asks for (Oliveira et al., IEEE JBHI, doi:10.1109/JBHI.2021.3137048) and its platform citation (Pollard et al., Nature Health 1(8):792-795, 2026). The full dataset is 5,272 recordings of 1,568 subjects; 60 percent is public, the rest held back for the 2022 Challenge. |
| **Genomics (3D folding divergence, D1; offline, not adopted)** | [Gilbertson et al.'s example predictions](https://doi.org/10.5281/zenodo.13900918), Zenodo 13900918 (creator Gilbertson, Erin): Akita's predicted 3D contact maps for 1000 Genomes individuals | **CC BY 4.0** (the record, read 2026-11-26; the article, Mol Biol Evol 41(10):msae209, 2024, is CC BY-NC 4.0, and nothing of it is used) | **No weights ship**: the pre-registered predictor fell short of its criterion and the page shows nothing from it | The labels of D1's per-window ridge regressions (`references/genomics-3d-divergence-preregistration.md`). `docs/measurements/genomics-3d-divergence-2026-11-26.json` holds only the fitted figures and carries the credit in its `attribution` object, added 2026-11-26 after the licence audit found it missing |
| **DeFi (QCNN on liquidations, offline; Round 86, batch 8)** | [Spadea and Seneviratne, *From Risk to Rescue* dataset](https://doi.org/10.6084/m9.figshare.31058368.v1), Figshare 10.6084/m9.figshare.31058368.v1: Aave v3 on Polygon in FinSurvival's survival tables (`data.zip`, 13,863,498,879 bytes, MD5 d9f43ce5010d10a1f836719e795c6db7; read 2026-11-27); only `data/Borrow/Liquidated/data.csv` is read | **CC BY 4.0** (the Figshare record, read 2026-11-27) | **Yes, with the credit**; 4,096 test-window borrows ship, each reduced to its eight inputs and a label computed here, with no account, transaction or other identifier | The DeFi QCNN's pre-registered task (`references/defi-qcnn-aave-v3-preregistration.md` and its addenda): a borrow liquidated within 30 days. `scripts/data/defi_qcnn_inputs.py` writes the eight chosen inputs outside the repository; the record (`docs/measurements/defi-qcnn-aave-v3-2026-11-27.json`) and the comparison's page file (`web/public/data/defi/qcnn_comparison.json`) hold figures only, with the credit; the circuit's page file (`web/public/data/defi/defi_qcnn.json`) holds the sample the tab re-scores. That the eight inputs are the account's history before the borrow is checked on the table (`docs/measurements/defi-inputs-prior-history-2026-11-27.json`) |
| **Genomics (D1 v2: per-haplotype 3D divergence; Round 86, batches 8 and 45)** | AkitaV2's trained human models, folds 0, 2, 3, 4, 6 and 7 (`gs://basenji_hic/3-2021/models/f{k}c0/train/model0_best.h5`, 12,854,344 bytes each, MD5s checked against the bucket: folds 2, 3, 4, 6 and 7 on download, fold 0 on 2026-12-19; Smaruj, Kamulegeya, Kelley and Fudenberg, PLoS Comput Biol 21(2), e1012824, 2025), and the basenji code (Apache-2.0) | **Apache-2.0** (the basenji README's "Model weights license" section, added 2026-12-12 in calico/basenji#225; confirmed by email by David Kelley on 2026-12-12 and Geoffrey Fudenberg on 2026-12-14) | **The weights are not redistributed**; predictions derived from them ship in the genomics card, with the credit | Downloaded on the owner's approvals of 2026-11-27 and 2026-12-12, kept outside the repository. The labels and the fit followed `references/genomics-3d-divergence-v2-preregistration.md` (frozen 2026-12-13); nothing derived was published before 2026-12-19, the date the owner gave the authors |
| **Medical (frozen audio features for the murmur study, offline)** | [PANNs CNN14](https://zenodo.org/records/3987831), `Cnn14_mAP=0.431.pth` (327,428,481 bytes, md5 541141fa2ee191a88f24a3219fff024e), trained on AudioSet by Kong et al. | **Creative Commons Attribution 4.0 International** | **Yes, with the attribution**; the weights are not redistributed | Round 86 (the owner's approval of 2026-11-14 for this one download): `scripts/train/panns_cnn14.py` rebuilds the forward pass from the checkpoint and computes each window's 2,048-d embedding offline; only aggregate figures reach the record and the card, which credit Kong et al., IEEE/ACM TASLP 28 (2020) and the Zenodo record. AudioSet holds no CirCor recording. The chest X-ray card's rule against ImageNet weights concerned that card; this one uses public pretrained features by the owner's choice. |
| **Medical (3D nodules, offline)** | [LIDC-IDRI](https://www.cancerimagingarchive.net/collection/lidc-idri/) (TCIA), version 4 (2020-09-21): the 883 CT series of 875 patients that hold a pylidc cluster of the readers' marks, 215,912 files, each checked against the MD5 TCIA's API lists and each series against its ImageCount (`docs/measurements/lidc-stream-2026-11-24.json`) | **CC BY 3.0** ([licence](https://creativecommons.org/licenses/by/3.0/)) | **Yes**, with the credit | Credit, as TCIA's collection page asks: the data citation, Armato III, S. G., et al. (2015), *Data From LIDC-IDRI*, doi:10.7937/K9/TCIA.2015.LO9QL9SX; the authors' recommended paper, Armato et al., Medical Physics 38(2), 915-931 (2011), doi:10.1118/1.3528204; pylidc's paper, Hancock and Magnan, Journal of Medical Imaging 3(4), 044504 (2016), doi:10.1117/1.JMI.3.4.044504, since its clusters define the nodules; and the acknowledgement of the National Cancer Institute and the Foundation for the National Institutes of Health. Use is subject to [TCIA's Data Usage Policies and Restrictions](https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/), which forbid attempts to identify participants. The scans stay on this machine; only twelve 28 mm test crops ship (below). For research and demonstration, not clinical use. |
| **Satellite** | [ESA Anomaly Dataset](https://zenodo.org/records/12528696), Mission1 lightweight channels 41-46 | **CC BY 3.0 IGO** | **Yes** | Missions are anonymised `Mission1/2/3` - they are **not** named Sentinel anything. Multi-year telemetry, ~15.4M samples per channel; Mission1 spans 14 years by the benchmark paper's Table 1 (Mission2, 3.5). Cite the benchmark as its README now asks, Kotowski et al., *European Space Agency Dataset and Benchmark for Real-World Anomaly Detection in Spacecraft Time Series*, Journal of Data-centric Machine Learning Research (DMLR), 2026 (earlier version arXiv:2406.17826), and the dataset record (creators De Canio, Kotowski and Haskamp); Zenodo record 15237121 (v2, 2025-04-17) supersedes the v1 record 12528696 linked here, under the same CC BY 3.0 IGO. Only labels whose `anomaly_types.csv` Category is `Anomaly` count as positives; the annotated **rare *nominal* events** are not faults and scoring them as such would inflate the anomaly rate. |
| **Satellite (second model)** | [OPS-SAT-AD](https://doi.org/10.5281/zenodo.12588359), version 1 | **CC BY 4.0** | **Yes - including the data itself** | Article: Ruszczak, Kotowski, Evans and Nalepa, *The OPS-SAT benchmark for detecting anomalies in satellite telemetry*, Scientific Data 12, 710 (2025), doi:10.1038/s41597-025-05035-3. Dataset, which CC BY 4.0 asks to be credited too: Ruszczak, Kotowski, Nalepa and Evans, *OPSSAT-AD - anomaly detection dataset for satellite telemetry*, Zenodo, doi:10.5281/zenodo.12588359 (version 1, 2024), the version this project uses; the concept DOI 10.5281/zenodo.12588358 resolves to version 2, whose files differ (the list above). Code MIT at `kplabs-pl/OPS-SAT-AD`. 2,123 annotated segments across 9 channels from ESA's OPS-SAT CubeSat, 20.4% anomalous, with 19 precomputed per-segment features and the benchmark's own train/test split. Its feature table (`dataset.csv`) is 507 KB; the raw `segments.csv` is about 18 MB. It is not the only corpus whose data ships here - slices of WDBC, PaySim, AMLworld, BreastMNIST, ESA-ADB and gnomAD ship too (sections 2, 2b and 4). The published test partition ships entire inside the model's own HF repo as `eval_sample.json`, and the browser re-scores the exported graph on it. A **different task** from ESA-ADB above: segment classification, not forecasting, so the two scores are not comparable and neither is the other's baseline. |
| **Telecom (declared, NOT implemented)** | [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html), [Engelen-corrected](https://intrusion-detection.distrinet-research.be/WTMC2021/) | **the provider's two pages disagree** | **No** | Re-checked 2026-08-05, and the earlier wording here was too strong. The CIC's institute-level FAQ states *"You may redistribute, republish, and mirror our datasets in any form; however, any use or redistribution of the data must include a citation"*, and places it under commercial use. The CICIDS2017 dataset page itself says only *"publicly available for researchers"* and names no licence. So terms ARE stated, they just conflict - which is an unresolved ambiguity, not a permission, and the same class of question Round 19 settled by removing the ImageNet dependency rather than guessing. The Engelen redistribution is separately hosted and states nothing. **Absent a consistent affirmative grant, neither is bundled or redistributed.** **No code path loads it:** `cicids2017_fixed_dir()` is never called; the shipped telecom model trains on synthetic telemetry. Cite Engelen, Rimmer & Joosen (WTMC 2021) *and* Sharafaldin et al. (2018). |
| **Telecom (network-layer; adopted and IMPLEMENTED)** | [5G-NIDD](https://doi.org/10.23729/e80ac9df-d9fb-47e7-8d0d-01384a415361) - labelled attack traffic captured on a live 5G test network. **113 columns** in `BTS1_BTS2_fields_preserved.csv`, of which 67 are dropped as leaks, identifiers, constants, duplicates, a per-file label or all-null, leaving **46 features**. **Rows changed, as CC BY 4.0 section 3(a)(1)(B) requires noting:** the file holds 281,529 flows twice under contradictory labels and the Benign copy is removed, leaving 934,361 of its 1,215,890 rows (`references/5g-nidd-metric-profile.md`). Corrected Round 55: this cell said "NOT yet implemented", "no code path loads it yet" and "52 columns", and all three were false - `datasets.py` fetches it, `scripts/train/telecom_nidd.py` trains on the corpus's flows, and `telecom_ids.nidd` ships with a full metrics record. The attribution obligation itself WAS discharged and renders in `ModelPanel`; only the prose went stale | **CC BY 4.0** | **Yes - attribution required** | **This row is a withdrawn rejection**: until Round 47 the dataset sat in section 7 as NOT commercial-OK, read at a mirror (IEEE DataPort) that names no licence; [the note there](#removed-from-this-list-5g-nidd-whose-rejection-is-withdrawn) says why that was wrong. The authors' repository of record is Fairdata/Metax, DOI [10.23729/e80ac9df-d9fb-47e7-8d0d-01384a415361](https://doi.org/10.23729/e80ac9df-d9fb-47e7-8d0d-01384a415361), which returns **CC BY 4.0** with `access_type: Open` and `restriction_grounds: []`. **CC BY 4.0 REQUIRES ATTRIBUTION**: publishing the data, or any model trained on it, must credit the dataset authors as named in the Metax record - the same obligation the WDBC and OPS-SAT-AD rows carry, and a permissive licence does not remove it. **A code path loads it: `datasets.py` -> `scripts/train/telecom_nidd.py`**, and adopting it is not a drop-in: the shipped telecom model classifies QKD-layer attacks from QKD physical observables, 5G-NIDD classifies network-layer attacks from flow statistics, and the measured overlap is zero in both the label space and the feature space (`docs/deliverable-verification.md`). It is therefore a **separate** network-layer model rather than a replacement for the synthetic telemetry in section 3. The published comparison point on this corpus is Wang, Fok & Thing, arXiv:2504.20436 - recorded in `references/REFERENCES.md` under WS2, because section 5 requires each published card to name the baseline it is measured against. |
| **Telecom (cross-testbed check, offline; Round 86, batch 9)** | [NetsLab-5GORAN-IDD](https://zenodo.org/records/18923275), Zenodo 18923275 (2025-09-26; Abed Zadeh, Civciss, Wickrama Arachchilage, Liyanage and Sandeepa; doi 10.1109/IEEEDATA.2025.3614167): a 5G O-RAN testbed's traffic as Zeek connection logs, `Network_Dataset.csv` (227,184,406 bytes, MD5 68d0a0c964a1134aca5bd1a287170315, equal to Zenodo's), 1,723,817 rows | **CC BY 4.0** (the Zenodo record, read 2026-11-27) | **No weights from it**: it is scored, never trained on, and no row ships | The re-run's cross-testbed check (`references/telecom-nidd-clean-protocols-preregistration.md`): 5G-NIDD models trained on the mapped Argus inputs only, scored on its shared classes by a fixed map of its Zeek fields (durations, packet and byte counts, rates and loads by Argus's definitions, protocol); its figures carry this credit. Its PCAP archives (16.4 GB) are not fetched. It shares authors with 5G-NIDD, so it tests across testbeds, not across independent labs. |
| **Medical (external test of the BreastMNIST models, offline; Round 86, batch 12)** | [BUS-BRA](https://zenodo.org/records/8231412), Zenodo 8231412 (Gomez-Flores, Gregorio-Calas and Pereira, Medical Physics 51(4):3110-3123, doi 10.1002/mp.16812): 1,875 breast ultrasound images of 1,064 patients from Brazil with biopsy-proven labels, `BUSBRA.zip` (133,917,740 bytes, MD5 1f8b2be6476d58fc97bfb5e5a1ea9bab, equal to Zenodo's) | **CC BY 4.0** (the Zenodo record, read 2026-11-28); the archive's `LICENSE.txt`, in MIT-style terms, requires that work using it cite the article above and keep its notice | **Weights from it, without labels**: the four BreastMNIST models are scored on it, never trained on it, but the client encoder of `medical_fl.encoder_square_head`, public since 2026-11-30, was fitted without labels on the 940 images of its 532 patients at even positions (the row of the encoder-head pools below), and its card carries this credit; no image or per-patient figure ships | The external test of the four published BreastMNIST models (`references/medical-busbra-external-test-preregistration.md`): each image resized whole to $`28 \times 28`$ by cubic spline as MedMNIST v2 states its method; aggregate figures only, and they carry this credit. |
| **Medical (second external site for the BreastMNIST models, offline; Round 86, batch 13)** | [BrEaST-Lesions-USG](https://doi.org/10.7937/9WKK-Q141), version 1 (The Cancer Imaging Archive; descriptor: Pawlowska et al., Scientific Data 11:148, 2024, doi 10.1038/s41597-024-02984-z): 256 breast ultrasound images of 256 patients from Poland, labels confirmed by biopsy or follow-up, `BrEaST-Lesions_USG-images_and_masks-Dec-15-2023.zip` (69,862,076 bytes, SHA-256 c32e49cdfa54042e065582d0cb35978b5fc5e5b5e461b33bf773fb50cfdad355, equal in length to TCIA's) and its clinical sheet | **CC BY 4.0** (the collection page, read 2026-11-28), under TCIA's Data Usage Policy, which requires the data citation above | **No weights from it**: it is scored, never trained on, and no image or per-patient figure ships | The second site, framing and normalisation checks of the BreastMNIST models (`references/medical-breast-framing-normalisation-second-site-preregistration.md`); aggregate figures only, and they carry this credit. |
| **Medical (BUSI lesion-crop retraining, offline; Round 86, batch 14)** | [BUSI](https://doi.org/10.1016/j.dib.2019.104863) (Al-Dhabyani, Gomaa, Khaled and Fahmy, Data in Brief 28:104863, 2020), fetched from the Kaggle re-upload `aryashah2k/breast-ultrasound-images-dataset` (204,421,470 bytes, SHA-256 7fffc86a517934da55021f66641d81383058d26a30adb0ffab3780ca7e52d57d) | **None published by its authors**; the re-upload's CC0-1.0 tag is its uploader's, who is not an author, and grants no rights the uploader does not hold | **Weights trained on it are staged privately on the Hub only** (`models/busi_crop_students_hub.json`); public publication is the owner's decision. By an error, the two students' `weights.json` files were tracked in this public repository from 2026-11-29 until 2026-12-01; on the owner's choices of 2026-12-01 they were removed from its whole history on 2026-12-01, when the repository was re-created from the rewritten history (the old one is private), and they are kept locally, outside the repository, on the machine that exported them | The BUSI-crop retraining of the two BreastMNIST students (`references/medical-busi-crop-students-preregistration.md`, data card `references/medical-busi-data-card.md`); no image, crop or per-image figure ships. |
| **Medical (encoder-head second pre-registration, unlabelled pools, offline; Round 86, batch 19)** | Breast: [BUS-UCLM](https://doi.org/10.17632/7fvgj4jsp7.3) v3 (Mendeley, 2025-01-27; its 37 Doppler images left out), [BUSI_WHU](https://data.mendeley.com/datasets/k6cpmwybk3/3) v3 (Mendeley, 2025-07-23), [Breast Ultrasound Image](https://data.mendeley.com/datasets/wmy84gzngw/1) (Rodrigues, Mendeley v1, 2017; source and device not stated), BUS-BRA's patients at even positions (the row of BUS-BRA's external test holds its record), and [MedMNIST+](https://zenodo.org/records/10519652) BreastMNIST at 64 px (Zenodo v3.0; MD5 742edef2a1fd1524b2efff4bd7ba9364, the same splits). General: [FETAL_PLANES_DB](https://zenodo.org/records/3904280), [HC18](https://zenodo.org/records/1327317), [PSFHS](https://zenodo.org/records/10969427), [the African fetal planes set](https://zenodo.org/records/7540448), [TN5000](https://doi.org/10.6084/m9.figshare.28455641) (figshare; its data archive only) and [FASS](https://data.mendeley.com/datasets/4gcpm9dsc3/1). Every file is checked against its repository's checksum (Zenodo MD5, figshare MD5, Mendeley SHA-256), in each folder's `MANIFEST.json` | **CC BY 4.0** for every set, read at each repository's API on 2026-11-30 (TN5000's figshare record says "CC BY"); BreastMNIST's 64 px copy as MedMNIST asserts it, **CC-BY-4.0 asserted by MedMNIST; the BUSI authors publish no licence** (the row above) | **Yes, with attribution** (CC BY 4.0 section 3(a)): the client encoder of `medical_fl.encoder_square_head`, public since 2026-11-30 on the owner's approval, was fitted without labels on BreastMNIST's 546 training images, BUS-UCLM, BUSI_WHU, Rodrigues 2017 and BUS-BRA's patients at even positions (`src/qsh/models/registry.py`), and its card credits each of them; the general pools and the 64 px copy fit no published weights | No label of any pool image is read. The pools and their EDA (`docs/measurements/breast-ultrasound-pool-2026-11-30.json`, `scripts/build_breast_ultrasound_pool.py`) serve `references/medical-encoder-head-second-preregistration.md`; no image, crop or per-image figure ships. Excluded at source: UDIAT, OASBUD, QAMEBI and BUSV (non-commercial), BUS-CoT and BUS_UC (images taken from sources whose terms forbid it), and BUSI (no licence from its authors). |
| **Telecom (5G-Attacks PFCP check, offline; Round 86, batch 14)** | [5G-Attacks](https://github.com/clem272001/5G-Attacks) at commit 9d0dac9d012e8635c353a785ace2dc9ce40b8968 (tarball SHA-256 9d41d94056a3b5e6a7ee71dc33e6c9dde82e0eea5a0eaf9e2d0aca9024ae63cd) | **Apache-2.0** (the repository's LICENSE) | **No weights from it**: detectors are fitted for the check and not kept | `references/telecom-5g-attacks-pfcp-preregistration.md`; aggregate figures only, no packet or address. |
| **Telecom (CTD5G PFCP check, offline; Round 86, batch 14)** | [CTD5G](https://zenodo.org/records/15853959), Zenodo 15853959 (Hoger, Owezarski and Durand Nauze, version 1.0, 2025-07-10; `CTD5G.zip`, 1,190,949,449 bytes, MD5 137da3abf4b6ce0a949318a36b3db629, equal to Zenodo's) | **GPL-3.0-or-later** (the Zenodo record), a software licence on a data deposit | **No weights from it**: detectors are fitted for the check and not kept; none of the generator's GPL-3.0 code is copied (its labelling is re-implemented) | `references/telecom-ctd5g-pfcp-preregistration.md`; batch 15's `references/telecom-ctd5g-pfcp-structure-preregistration.md` and its post-hoc addendum `references/telecom-ctd5g-pfcp-structure-preregistration-addendum-header.md` read the same captures (PFCP header and top-level IE types and lengths only); aggregate figures only, no packet or address. |
| **Telecom (SAGE-5GC's own code on 5G-Attacks, offline; Round 86, batch 15)** | [SAGE-5GC](https://github.com/pralab/sage-5gc) at commit 792012807b56b1eb68df6b6e55a2aacfc51747f8: its released `data/` (5G-Attacks captures as it processed them) and code, 19 files fetched one by one and held to their git blob hashes, kept outside this repository | **MIT** (the repository's LICENSE); the data derive from 5G-Attacks (Apache-2.0, the row above) | **No weights from it**: its detectors are fitted for the check in an isolated environment and not kept; none of its code or data is copied into this repository | `references/telecom-sage5gc-own-code-preregistration.md`; aggregate figures only, no packet or address. |
| **Satellite (finite-key cross-check, offline; Round 86, batch 12)** | [SatQKD_sim_data](https://zenodo.org/records/8101679), Zenodo 8101679: the CSVs behind the figures of Sidhu et al., "Finite key performance of satellite quantum key distribution under practical constraints" (arXiv:2301.13209), computed with SatQuMA, `satqkd_sim_data.zip` (462,957 bytes, MD5 840ea08bf010513ead020cfc4adb8331, equal to Zenodo's) | **CC BY 4.0** (the Zenodo record, read 2026-11-28) | **No weights from it**: figures are recomputed from its own terms and no row ships | `references/satellite-satqkd-key-length-preregistration.md`: Eq. (2) of the paper on every row of its Fig5a files, and this project's three-intensity bound on the zenith pass of its Fig7; no SatQuMA code is run or copied. |
| **Telecom (honest QKD false alarms, offline; Round 86, batch 41)** | [QKD Network Characterisation and Coexistence Datasets](https://doi.org/10.5281/zenodo.21792844), Zenodo 21792844 (IrelandQCI Project / CONNECT Centre, Trinity College Dublin; 2026-08-04): QBER and secure key rate of a Toshiba LE research system under attenuation transients, and of a Toshiba MU system with classical light injected, at 0 and 50 km of added fibre. Fetched 2026-11-25; each file's MD5 is checked against the record before it is read | **CC BY 4.0** (the record and its `LICENSE.txt`, read 2026-12-10) | **No weights from it**: counts and rates are computed from its rows and no row ships | `references/telecom-qkd-honest-false-alarms-preregistration.md`: false alarms of a per-setting QBER monitor on honest rows when the operating condition shifts. Every row is honest, so nothing here concerns detecting attacks; the record `docs/measurements/irelandqci-honest-false-alarms.json` names the DOI, the licence and the attribution. |
| **DeFi (liquidation arithmetic, offline; Round 86, batch 12)** | [RED-LIQ-2026](https://zenodo.org/records/23020998), Zenodo 23020998 (not peer-reviewed): Aave V3 Ethereum `LiquidationCall` events with raw amounts and no prices, `red_liq_2026_v1_1_liquidations_unique.jsonl.gz` (370,460 bytes, MD5 dc272b3e3195be611abc62b0536e6d61, equal to Zenodo's) | **CC BY 4.0** (the Zenodo record, read 2026-11-28) | **No weights from it**: ratios are computed from its raw integers and no row, address or transaction hash ships | `references/defi-red-liq-liquidation-arithmetic-preregistration.md`: the lending page's bonus rule against the 2026 events with one asset as debt and collateral, and Aave's rule with the liquidation protocol fee read on chain at the preset's block. |
| **Telecom (PFCP attack days, offline; Round 86, batch 12)** | [5GC PFCP Intrusion Detection Dataset](https://doi.org/10.21227/e0gj-ev03), Zenodo 7888347 (the SANCUS project, Horizon 2020 grant 952672): four PFCP denial-of-service runs on an emulated 5G core, CICFlowMeter flows; the three attack archives (31,142,651, 22,174,343 and 49,245,750 bytes, MD5 6ab5803f7be2b1b7218e1b8d087c7578, 3671d5d8e2c1a01d61fca93e309968f3 and 431014a3d97a8c50c2d11a1e31ac96df, equal to Zenodo's) | **CC BY 4.0** (the Zenodo record, read 2026-11-28) | **Not shipped**: a detector is fitted on three attack days and scored on the fourth, offline; no weights and no row ship | `references/telecom-pfcp-held-out-day-preregistration.md`: the UPF flows at the 120-second timeout; aggregate figures only, and they carry this credit. Its pcaps and balanced CSVs are not used. |

**ESA-ADB channels are distributed as Python pickles.** Unpickling arbitrary downloaded bytes
executes whatever the stream asks for, so `qsh.models.datasets` loads them through a **restricted
unpickler** with an explicit class allowlist, derived by parsing the opcodes with `pickletools`
(which reads without executing). That allowlist is enforced at `find_class`, so the load is safe by
construction rather than because someone inspected one file once.

## 2. Bundled demo samples (committed, offline)

| File | Licence | Source |
|---|---|---|
| `data/finance/paysim_sample.tsv`, `web/public/data/finance/paysim_sample.json` | **CC BY-SA 4.0 (ShareAlike)** | Kaggle [ealaxi/paysim1](https://www.kaggle.com/datasets/ealaxi/paysim1), Lopez-Rojas et al. 2016. **PaySim is a simulator: these are synthetic transactions** generated from aggregated real mobile-money logs - the Kaggle title is *"Synthetic Financial Datasets For Fraud Detection"*. Earlier revisions of this file called them "real PaySim transactions", which was wrong. Fraud is **oversampled** for demo balance; the simulator's base rate is 0.13%. **ShareAlike applies to these bundled files**: they are Adapted Material and must be redistributed under CC BY-SA 4.0, not under the project's Apache-2.0. Since Round 84 `paysim_sample.json` carries `licence`, `licence_url` (the CC BY-SA 4.0 deed), `attribution` (Lopez-Rojas, Elmir and Axelsson, EMSS 2016) and `modifications`; its rows are unchanged. The demo's linear model reads four of the eight columns (amount, cross_border, night_tx, new_payee); device_risk and geo_mismatch are computed from PaySim's balance columns, which the dataset's description says must not be used for fraud detection because fraudulent transactions are cancelled; since Round 84 no shipped model reads them, and they stay in the TSV as its generator wrote them. The JSON's 400 rows (the TSV holds 4,000) are the fitting rows of the demo's logistic surrogate, and the private-inference figure no longer encrypts them. |
| `data/genomics/pgs000783_breast_cancer.tsv`, `g1k_dosages_pgs000783_slice.tsv`, `pgs000072_breast_cancer.tsv`, `g1k_dosages_pgs000072_slice.tsv`, `pgs000072_prs_retired.json`, `pgs000072_loci_retired.json`, `pgs000001_breast_cancer.tsv`, `g1k_dosages.tsv`, `g1k_panel.tsv` | see section 4 | PGS Catalog PGS000783 (active; CC BY 3.0 IGO), PGS000072 (retired; CC BY 4.0) and PGS000001 (retired; its paper, Mavaddat et al. 2015 in JNCI, is CC BY on Europe PMC,
PMC4754625, read 2026-12-03) + 1000 Genomes phase 3 (read through the Ensembl REST API; IGSR). PGS000783's and PGS000072's scoring files are the Catalog's, unchanged, under one first line this project added that records its source, checksum, licence and citations; PGS000001's, retired, is a four-column extract (rsID, alleles and weight) whose first line records the Catalog's default terms, as its API still gives them (read 2026-12-06). PGS000783's dosage slice is PGS000072's columns for its 162 variants, every one of which is a PGS000072 variant with the same rsID, position, alleles and published frequency (`scripts/data/derive_g1k_dosages.py`). PGS000072's browser payload and locus file were moved out of `web/public/` when it retired, as PGS000001's payload was, so the page serves neither. Cell counts are tabulated in section 4. The 2,504-individual matrices (`g1k_dosages_full.tsv` for PGS000001, `g1k_dosages_pgs000072.tsv` and `g1k_dosages_pgs000783.tsv`) are **not committed**: they are gitignored; `scripts/data/fetch_g1k_dosages.py` regenerates PGS000072's and `scripts/data/derive_g1k_dosages.py` PGS000783's from it. |
| `data/satellite/smap_msl_telemetry.tsv` and `web/public/data/satellite/telemetry.json` (NASA SMAP/MSL) | **no licence granted by any provider** (checked again at source on 2026-10-30) | **Removed from the tree in Round 84, and nothing reads either.** OPS-SAT-AD (CC BY 4.0, next row) replaced them: the browser's satellite anomaly verdict and SHAP score its segments in plaintext, and the full deployment's CKKS telemetry stage scores the same segments with the same demo regression, read by `qsh.data.loaders.load_opssat_segments` from a byte-identical copy under `data/satellite/`. The registry keeps the record as `DS_SMAP_MSL`, "no licence granted for the data", attached to no model, loaded by nothing and not publishable. Why there is no licence, which is why neither file ships (this file's own rule, section 8: *"SILENCE IS NOT PERMISSION"*): it is not a US Government work, since 17 U.S.C. 101 defines one as prepared by a federal officer or employee, JPL is a Caltech-managed FFRDC whose staff are Caltech employees, and the upstream licence file claims Caltech copyright. NASA SMAP/MSL via [Telemanom](https://github.com/khundman/telemanom), Hundman et al. 2018 (KDD), NASA JPL. The Telemanom repository is **self-contradictory about its own code**: the README shows an Apache-2.0 badge while the only licence file, `LICENSE.txt`, is a Caltech/JPL BSD-3-style copyright assertion (*"Copyright (c) 2018, California Institute of Technology... All rights reserved"*). Either way it covers the **code**; **the telemetry carries no licence statement anywhere**, and the Kaggle mirror it links to is labelled *"Data files (c) Original Authors"*. The public-domain reading rests on NASA SPD-41a (*"should be released with a Creative Commons Zero license"* - a *should*, not a grant) plus 17 U.S.C. section 105, which removes **US** copyright only and does not clear the work outside the United States. Treated as an inference, not a licence. **ESA-ADB (CC BY 3.0 IGO) is the satellite training corpus.** |
| `web/public/data/medical/breast_cancer_sample.json` | **CC BY 4.0** | Wisconsin Diagnostic Breast Cancer, [UCI ML dataset 17](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), redistributed in scikit-learn. Credit as UCI asks: Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). Breast Cancer Wisconsin (Diagnostic) [Dataset]. UCI Machine Learning Repository. doi:10.24432/C5DW2B. Since Round 84 the file holds all 569 rows in eight of the 30 columns, z-scored, split into the 398 the bundled regression and its scaler were fitted on (`samples`) and the 171 held out from both (`heldout`, with mean radius and mean texture in source units for the overlay plane), with the class recoded to 1 = malignant. It carries `licence_url` and a `modifications` note stating these changes (section 2c). Earlier revisions of this file said "public domain"; the UCI dataset page states *"This dataset is licensed under a Creative Commons Attribution 4.0 International (CC BY 4.0) license"*, so **attribution is required** - being bundled inside scikit-learn does not remove it. Commercial use is permitted. |
| `web/public/data/medical/heart_disease_sites.json` (Round 86) | **CC BY 4.0** | The processed Cleveland, Hungarian, Switzerland and VA Long Beach files of [UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease) (Janosi, Steinbrunn, Pfisterer and Detrano, 1989, the year the DOI's DataCite record gives, read 2026-11-26; the data were donated in 1988; DOI 10.24432/C52P4X, licence read on the UCI page 2026-11-13), each checked against the MD5 FLamby's download script checks, prepared as FLamby's Fed-Heart-Disease prepares them (`scripts/data/build_heart_disease_sites.py`): slope, ca and thal dropped, rows with a missing value removed, two categorical columns dummy-coded, the diagnosis binarised, a 66/34 split per hospital and each hospital standardised on its own training rows; 740 rows. The file carries the licence, the link, the credit and that list of changes. The medical page's four-hospital federation reads it. |
| `web/public/data/satellite/opssat_segments.json` and its byte-identical copy `data/satellite/opssat_segments.json` (Round 84) | **CC BY 4.0** | OPS-SAT-AD, the satellite anomaly-demo sample in place of SMAP/MSL, scored in plaintext by the browser and under CKKS by the full deployment, whose API image ships the copy under `data/`: the 19 published per-segment features of 159 segments of the benchmark's test partition, z-scored, with their labels, and a demo logistic regression fitted on 370 other segments of that partition (stratified, seed 0). Built by `scripts/data/build_heldout_payloads.py` from `models/satellite_opssat/eval_sample.json`, which the repository already tracks; nothing was downloaded. Credit: Ruszczak, Kotowski, Evans and Nalepa, Scientific Data 12, 710 (2025), and the dataset record, Ruszczak, Kotowski, Nalepa and Evans, Zenodo, doi:10.5281/zenodo.12588359 (version 1, whose rows these are). The file carries the licence link and a change note, and its credit names version 1's record, 10.5281/zenodo.12588359 (section 2c). The registry's `BUNDLED_DEMO_SAMPLES["satellite_comms"]` and `DEMO_SAMPLE_FILES` name the browser's copy. |
| `data/defi/aave_v3_core_reads.json` (Round 86, batch 6; tracked, not served) | **no licence instrument: facts read from public chain state** | Aave V3 Ethereum Core's parameters, rate curves, stored rates, totals and oracle prices for WETH, WBTC and USDC, read with read-only `eth_call` at block 26,492,593 (2026-11-25); the contract addresses from [aave-address-book](https://github.com/aave-dao/aave-address-book) (MIT) at `dae05ac`, read when
it was `bgd-labs/aave-address-book`; it has since moved to `aave-dao`, where the old name redirects and the commit resolves
(read 2026-12-03). Raw values only; the lending page's `aave_v3_core` preset is derived from them (`tests/test_r86_lending_aave_preset.py`). Aave's contracts are not copied, and the page re-implements the published liquidation rules, not their code: the current codebase, `aave-dao/aave-v3-origin` (Aave v3.7), is under the Business Source License 1.1 with an Additional Use Grant and changes to MIT on the earlier of 2027-03-06 or a date the DAO records; the original `aave/aave-v3-core` changed to MIT on the earlier of 2023-01-27 or a date the DAO recorded (each LICENSE read 2026-11-26). Block 26,492,593's timestamp, 2026-11-25 13:48:11 UTC, and `aave-address-book`'s MIT licence and commit `dae05ac` were read at source the same day |

> **One authority, checked by a test.** The four bundled demo samples' strings (finance, medical, genomics and
> satellite) are generated from
> `BUNDLED_DEMO_SAMPLES` in [`src/qsh/models/registry.py`](src/qsh/models/registry.py) and reaches the
> browser through `frontend_config()` -> `web/src/lib/config.defaults.json`.
> [`tests/test_demo_provenance.py`](tests/test_demo_provenance.py) asserts the shipped JSON, the baked
> config and the registry all carry the same text, and fails on any file that restates one of the
> corrected claims. This exists because the demo went on printing *"real PaySim mobile-money
> transactions"* through four separate rounds of correction: the string lived in six places and fixing
> four of them looked like fixing it.

> **Why PaySim is a demo sample and not the finance training corpus.** Whether CC BY-SA's ShareAlike
> propagates from a training set to model weights is **legally unsettled**. AMLworld's CDLA-Sharing
> answers that question explicitly in its own text (section 3.5), so it is the corpus the published finance
> model is trained on. PaySim stays as a bundled demo sample, which is plain redistribution under
> CC BY-SA with attribution - a case the licence does cover.

## 2b. Derived artefacts: 2D overlay slices and trained weights the demo serves

These are committed and served by the demo, so they are redistribution and belong in this register.
They are a different category from a demo sample: an overlay slice is a projection of a corpus, and
QCNN or student weights are a model fitted on one.

| File | Licence | Source and reasoning |
|---|---|---|
| `web/public/data/satellite/real_2d.json` | **CC BY 4.0** | OPS-SAT-AD test partition (529 segments), two of its published per-segment features. Ruszczak, Kotowski, Evans & Nalepa, *The OPS-SAT benchmark for detecting anomalies in satellite telemetry*, Scientific Data 12, 710 (2025), DOI 10.1038/s41597-025-05035-3; data Zenodo 10.5281/zenodo.12588359 (version 1, whose rows these are), credited in the file too, by version 1's record (section 2c). Redistributable, and it is the corpus the published OPS-SAT models train on (their train partition; these segments are held out from them). Since Round 84 it is generated from the tracked `models/satellite_opssat/eval_sample.json` (the same rows in the same order) and carries `licence_url` and `modifications`. |
| `web/public/data/medical/real_2d.json` | **CC BY 4.0** | Wisconsin Diagnostic Breast Cancer (UCI dataset 17), attribution required - same corpus and terms as `breast_cancer_sample.json` in section 2. Flagged `is_training_corpus: false` in the payload because the published medical models train on BreastMNIST: this is a **different cohort**, and the page says so. Since Round 84 the provenance no longer says BreastMNIST "cannot be redistributed" (it now says the 156-image test split is published on MedMNIST's CC BY 4.0, consistent with section 1), it states that these rows are the bundled regression's corpus with its 398 / 171 split, and it carries `licence_url` and `modifications` (two of 30 columns, rounded, class recoded). |
| `web/public/data/finance/real_2d.json` | **CDLA-Sharing-1.0 (SHARE-ALIKE)** | IBM AMLworld HI-Small held-out rows. Unlike trained weights, this slice **is** Data under CDLA-Sharing, so the reciprocity in section 3 of that licence does attach. The payload names the licence, credits Altman et al. and, since Round 84, carries the agreement's link (`licence_url`, cdla.dev/sharing-1-0) and a change notice (`modifications`), both rendered under the overlay. |
| `web/public/data/finance/student_heldout.json` (Round 84) | **CDLA-Sharing-1.0 (SHARE-ALIKE)** | The same 8,192 test-window rows as `real_2d.json`, all 114 computed inputs (32 of the transaction's own attributes and its accounts' features, 11 of them per-account aggregates computed causally; 79 per-transaction window features; 3 pair features), rounded to 7 significant figures: what the browser encrypts F7b's square network on since 2026-11-25 (`finance_aml.student` until then), and what the finance QCNN reads eight columns of since 2026-11-26. Copied from the tracked `models/finance_aml_gbm/eval_sample.json` by `scripts/data/build_heldout_payloads.py`; Enhanced Data under the same agreement, with its link, the credit and a change notice in the file. |
| `web/public/data/finance/transaction_graphs.json` (Round 86) | **CDLA-Sharing-1.0 (SHARE-ALIKE)** | The finance page's transaction network figure: six laundering-labelled components of the AMLworld test window, chosen by a fixed rule, and up to 30 edges around each of the 16 rows the published MLP can score. Account identifiers are replaced by letters per graph and timestamps by minutes from each graph's first edge. Enhanced Data under the same agreement; the file states the licence, link, credit and changes. Built by `scripts/data/build_transaction_graphs.py`. |
| `web/public/data/genomics/pgs000783_loci.json` (Round 86, batch 6) | **CC BY 3.0 IGO**, the credit naming the World Health Organization | The genomics page's locus plot: rsID, chromosome, GRCh37 position, effect allele and weight ($`\beta / \mathrm{SE}`$, as the file says) of the 158 variants the score uses, from the published scoring file (Kachuri et al., Nat Commun 11:6084, 2020), with the credit, the link and the change note. Four positions come from the scoring file's variant description, where its position column is blank. Built by `scripts/data/build_prs_loci.py`. PGS000072's file, for its 183 variants under CC BY 4.0, is kept as `data/genomics/pgs000072_loci_retired.json` and not served. |
| `web/public/data/genomics/akita_v2_d1v2.json`, `web/public/data/genomics/akita_v2_d1v2_maps.bin` (Round 86, batch 45) | AkitaV2's predictions (weights Apache-2.0) on 1000 Genomes haplotypes (IGSR's terms; not public domain) and GRCh38 (Ensembl) | D1 v2's card: each window's pre-registered figures and fitted model (the selected variants' GRCh38 positions, alleles and coefficients); for the 30 people the genomics payload ships (all in the test part), their alternate-allele counts at those variants, their label and the model's prediction; and maps pooled to 128 bins (each window's reference in float16, and for three of the 30 each haplotype's difference from the reference in int8). The file carries the model's and the data's credit, IGSR's citation (Nature 526:68-74, 2015) and the note that the labels are predictions, not measurements. Built by `scripts/data/build_d1v2_card.py` from outputs kept outside the repository. |
| `web/public/data/qcnn_tn_checks.json` (Round 86, batch 6) | figures computed from WDBC and OPS-SAT-AD (**CC BY 4.0**), ESA-ADB (**CC BY 3.0 IGO**) and this project's synthetic QKD telemetry (Apache-2.0), each credited in the file's `attribution` object; no data rows | The tensor-network checks of the medical, telecom and satellite QCNNs (`references/qcnn-tensor-network-checks-preregistration.md`): each circuit's largest Schmidt rank against its bound, and the test figures of the circuit, logistic regression and a matrix-product-state classifier, fitted on the corpora named in each QCNN's own row (WDBC, CC BY 4.0; the synthetic telecom rows, Apache-2.0; OPS-SAT-AD, CC BY 4.0; ESA-ADB, CC BY 3.0 IGO), whose credits the cards carry. Written by `scripts/train/qcnn_tn_checks.py`. |
| `web/public/data/finance/qcnn_comparison.json` (Round 86, batch 6) | **CDLA-Sharing-1.0**, Results; no rows | The finance QCNN's comparison on AMLworld HI-Small (`references/finance-qcnn-amlworld-comparison-preregistration.md`): each arm's test average precision with its 95 percent interval, the prevalence, the comparators above the seed that would ship and the simulability check. Figures of models fitted on AMLworld are Results under CDLA-Sharing-1.0 (sections 1.11 and 3.5); the file carries the licence, its link, the credit and the change note. Written by `scripts/train/finance_qcnn_comparison.py --record`. |
| `web/public/data/finance/student_weights.json` (Round 84) | as `models/finance_aml_student/weights.json` (section 5) | A byte-identical copy of the published student's weights, bundled so the encrypted path ran that model without a Hub fetch until F7b's square network replaced it on 2026-11-25; no file under `web/src` reads it since, and `scripts/measure_decision_curve.py` checks that it is still the published file before it scores the student's decision curve. Trained weights are Results under CDLA-Sharing-1.0 (sections 1.11 and 3.5), so no share-alike attaches. |
| `web/public/data/finance/square_student_weights.json` (Round 86, F7b) | **CDLA-Sharing-1.0**, Results | F7b's square network, which replaced the linear student on the finance page on the owner's choice of 2026-11-25: the exported seed's fitted weights, the fit window's scaling and clip, a Platt map fitted on the validation window after the pre-registered run, and the record's figures; no rows. Fitted on AMLworld HI-Small, whose trained weights are Results under CDLA-Sharing-1.0 (sections 1.11 and 3.5), so no share-alike attaches. Written by `scripts/train/finance_square_student_page.py export`. |
| `web/public/data/genomics/real_2d.json`, `data/genomics/gnomad_af_pgs000783.json`, `data/genomics/gnomad_af_pgs000072.json`, `data/genomics/gnomad_af.json` | **CC0 1.0** | gnomAD genome allele frequencies, read through Ensembl's REST variation endpoint (release 116, populations `gnomADg:*`), not from any gnomAD service; Ensembl's response does not name the gnomAD release, so none is claimed here. `gnomad_af_pgs000072.json` was written by `scripts/fetch_gnomad_af.py`: for each of PGS000072's scored variants, keyed by rsID, the frequencies of the allele the page's dosages count (resolved on the same Ensembl record), with that allele's frequency over 1000 Genomes' 503 Europeans beside them. `gnomad_af_pgs000783.json` is the **active** cache, its entries for PGS000783's 162 variants, copied by `scripts/data/derive_g1k_dosages.py` (null for the 4 the dosages leave unscored). `real_2d.json` plots 152 of the 158 scored, gnomAD's East Asian against its non-Finnish European group: Ensembl lists no frequency of the effect allele in one of the two groups for the other 6, and every kept point's non-Finnish European frequency is within 0.1 of its 1000 Genomes European one. `gnomad_af.json` is the retired rsID-keyed cache for PGS000001's 77 variants, which nothing reads. CC0 waives attribution; the overlay credits gnomAD with the link back its terms ask for, states their one condition (that users not attempt to re-identify participants), and carries the CC0 link and a change note. It is a different thing from the page's own genotypes, 30 1000 Genomes individuals in the browser payload (section 4). |
| `models/qcnn_medical/weights.json`, `web/public/data/medical/qcnn_weights.json` | **CC BY 4.0** | Variational QCNN angles (8 wires; the 9-wire artifacts were deleted in Round 84) fitted on 8 of the 30 WDBC features. Attribution-only, so publishing weights raises no reciprocity question; the files' `provenance` names the corpus, its licence with the link, and UCI's credit. |
| `models/qcnn_finance/weights.json`, `web/public/data/finance/qcnn_weights.json` | **CDLA-Sharing-1.0**, Results | Since Round 86's batch 6 (the owner's choice of 2026-11-26), the AMLworld circuit of the pre-registered comparison: 77 angles at 8 wires, fitted on eight of AMLworld HI-Small's 114 inputs. Trained weights are Results under CDLA-Sharing-1.0 (sections 1.11 and 3.5), so no share-alike attaches; the files' `provenance` names AMLworld, its licence with the link, and IBM's paper. Until then they were the PaySim circuit (four columns, 4 wires) under CC BY-SA 4.0, the exception the note below records. Written by `scripts/export_finance_qcnn_amlworld.py`. |
| `models/qcnn_telecom/weights.json`, `web/public/data/telecom/qcnn_weights.json`, `models/qcnn_telecom_q7/weights.json`, `web/public/data/telecom/qcnn_weights_q7.json` | **Apache-2.0** (generated here; see the note below) | Fitted on synthetic QKD-attack telemetry produced by this repository's own generator (`qsh.qml_ids.attacks`; class structure per Al-Kuwari et al., arXiv:2509.14282), at 8 and 7 wires. No third-party terms attach; the files' `provenance` states the licence. |
| `models/qcnn_satellite_opssat/weights.json`, `models/qcnn_satellite_opssat/tree.json` (Round 86, 2026-11-24) | **CC BY 4.0** | The satellite QCNN on OPS-SAT-AD: 77 angles at 8 wires, fitted on eight of the nineteen per-segment features of the benchmark's training partition, and `tree.json`, the record of its exported tree-network graph (the graph's digest and its agreement with the state vector on all 529 test segments); no telemetry ships in either. The weights' `provenance` names the corpus, its licence with the link and the credit; `scripts/export_satellite_qcnn.py` reads both and writes the page file above. |
| `models/qcnn_satellite_esa/weights.json`, `models/qcnn_satellite_esa/tree.json` (Round 86, 2026-11-24) | **CC BY 3.0 IGO** | The same circuit on ESA-ADB Mission1: 77 angles at 8 wires, fitted on eight features of 64-step windows of channels 41-46, and `tree.json`, the record of its exported graph (agreement on all 115,064 test windows); no telemetry ships in either. The weights' `provenance` gives the credit as the dataset's paper (DMLR 2026) and its data's creators (Zenodo 12528696) ask, with the licence's URI, since Round 86's batch 36, which brought the file in line with the training script's text of batch 35. |
| `web/public/data/medical/qcnn_heldout.json` (Round 86) | **CC BY 4.0** | The 86 test rows of the medical QCNN's trainer split (seed 0, the last 15 percent), the 8 WDBC features it reads in their original units, with their labels: what the page runs the circuit over to re-score its recorded accuracy. Written by `scripts/data/build_qcnn_heldout.py` only after the trainer's circuit reproduces every recorded figure from them. Its `licence`, `licence_url` and `attribution` fields carry UCI's credit. |
| `web/public/data/finance/qcnn_heldout.json`, `data/finance/qcnn_heldout.json` (Round 86, batch 6) | **CDLA-Sharing-1.0**, Enhanced Data | The circuit's eight inputs, unrounded, for the 8,192 AMLworld test-window transactions `finance/student_heldout.json` already ships (a draw enriched to 2 percent laundering), with their labels and the figures the trainer's circuit gives on them, which the page's re-score reproduces; the second file is a byte-identical copy for the full deployment, whose image ships `data/`. Written by `scripts/export_finance_qcnn_amlworld.py`; its fields carry the licence, the link, IBM's credit and the change note. The PaySim QCNN's 600 test rows (CC BY-SA 4.0) were this file until then. |
| `web/public/data/telecom/qcnn_heldout.json` (Round 86) | **Apache-2.0** (generated here; see the note below) | The 480 test rows of the telecom QCNN's trainer split (seed 0) of `generate(n_per_class=400, seed=0)`, all 7 features, read by both the 8-wire and the 7-wire artifact. Same builder and the same condition. |
| `web/public/data/telecom/student_weights.json` (identical to `models/telecom_ids_student/weights.json`) | **Apache-2.0** (generated here; see the note below) | The 64-parameter telecom CKKS student (8 class scores over 7 features), distilled from `telecom_ids.qml` on the same synthetic telemetry. Its `licence` field states it. Published since 2026-11-13 as `qsh-telecom-ids-ckks-student` with a graph built from this file and the 600 held-out rows as its sample, under the same licence; a test holds this copy byte-identical to the pinned file. |
| `web/public/data/telecom/real_2d.json` | **Apache-2.0** (generated here; see the note below) | The 600 rows held out from `generate(n_per_class=300, seed=42)` by the telecom trainer's stratified split - the rows `telecom_ids.qml` and `telecom_ids.student` were scored on and never fitted on - not the 3,200-row seed-0 corpus a QCNN trains on. Its `licence` and `licence_url` fields state the licence. |
| `web/public/data/telecom/student_heldout.json` (Round 84) | **Apache-2.0** (generated here; see the note below) | The same 600 held-out rows with all 7 features, rounded to 7 significant figures: what the browser encrypts `telecom_ids.student` on. Regenerated from the repository's own generator and checked against `models/telecom_qml_ids/eval_sample.json` by `scripts/data/build_heldout_payloads.py`. |
| `web/public/data/telecom_nidd/real_2d.json` (Round 86, added to this register 2026-11-21) | **CC BY 4.0** | 5G-NIDD (Siriwardhana et al., IEEE Data Descriptions, doi:10.1109/IEEEDATA.2025.3592888; data DOI 10.23729/e80ac9df-d9fb-47e7-8d0d-01384a415361, CC BY 4.0 in its Fairdata record, read 2026-11-21): two of the 113 flow columns on 4,096 rows of a stratified held-out draw, after the Benign-labelled copies of one attacker's flood were removed. The file carries the licence, its link, the credit and the change note |
| `web/public/data/telecom_nidd/student_heldout.json` (Round 86, batch 6) | **CC BY 4.0** | 5G-NIDD (the credit as the row above): 2,048 flows of the teacher's test split, stratified by class, their 36 numeric columns standardised by the training rows and clipped to [-20, 20], the rows the telecom page's CKKS student was scored on (`scripts/train/telecom_nidd_student.py`, pre-registered) and, since Round 86's batch 12, the rows the federation's model is scored on only: the page's encrypted 5G-NIDD path runs the square network instead (`square_network.json`, below). The file carries the licence, its link, the credit and the change note |
| `web/public/data/telecom_nidd/student_weights.json` (Round 86, batch 6) | **CC BY 4.0** | The 5G-NIDD detector's CKKS student, a temperature-scaled multinomial logistic regression on those 36 columns, with its centre, scale and clip; fitted on 5G-NIDD (the credit as the rows above) and so under its licence, as every set of weights fitted on a CC BY corpus here is. The file carries the licence, its link, the credit and the change note (until 2026-11-26 it said Apache-2.0 and pointed to `student_heldout.json` for the credit) |
| `web/public/data/telecom_nidd/square_network.json` (Round 86, batch 12) | **CC BY 4.0** | The 5G-NIDD detector's square network, which replaced the linear student on the telecom page's encrypted path on the owner's choice of 2026-11-28 after its pre-registered run (`references/telecom-nidd-square-student-preregistration.md`, `scripts/export_telecom_square_network.py`): the exported seed's fitted weights with their centre, scale and clip, the parameter sets the criteria offered, the record's figures, and 2,048 flows of P2's test part (a time split in each capture file) on the 30 inputs without LEAF's six columns, raw, with their labels. Fitted on and drawn from 5G-NIDD (the credit as the rows above), so under its licence; the file carries the licence, its link, the credit and the change note |
| `web/public/data/telecom_nidd/federated.json` (Round 86, batch 6) | **CC BY 4.0** (fitted numbers and figures computed from 5G-NIDD; Apache-2.0 until 2026-11-26) | The federation of 5G-NIDD's two base stations (`scripts/train/telecom_nidd_federated.py`, pre-registered in `references/telecom-nidd-federated-preregistration.md`): the federated global model, the two stations' last local models and their FedAvg weights, each model's macro-F1 on each station's test flows and the federated model's after every round, and the base station of each of the 2,048 rows `student_heldout.json` ships. Computed from 5G-NIDD (the credit as the rows above), which the file credits in its `attribution` object; no flow ships in it |
| `models/telecom_nidd_federated/weights.json`, `onnx/model.onnx` and `eval_sample.json`, published as [Daemons-Q/qsh-telecom-5g-nidd-federated-ckks](https://huggingface.co/Daemons-Q/qsh-telecom-5g-nidd-federated-ckks) (Round 86, batch 6) | **CC BY 4.0** | The federated 5G-NIDD model on the Hub: its weights and graph, fitted on 5G-NIDD (the credit as the rows above), and 2,048 test flows as raw values. `weights.json` and `eval_sample.json` each carry the licence, its link, the credit and the change note, as the card's `license: cc-by-4.0` says; `weights.json` said Apache-2.0 with no credit until 2026-11-26, when it was corrected and re-uploaded on the owner's approval, and `models/hub_file_hashes.json` pins the revision |
| `web/public/data/satellite/student_heldout.json` (Round 86, added to this register 2026-11-21) | **CC BY 4.0** | OPS-SAT-AD's test partition, all 529 segments, the 19 published per-segment features rounded to 6 decimals with the published labels: what the satellite page encrypts for its student. The file carries the licence, its link, the credit and the change note |
| `web/public/data/satellite/boundary.json` (Round 86; its licence fields added 2026-11-21) | **CC BY 4.0** | The OPS-SAT segment classifier's probability on a grid over two of OPS-SAT-AD's 19 per-segment features, and in `near` the test segments within the slice, with their two feature values and published labels. Those are the corpus's values, and the file shipped without the licence, link, credit or change note until 2026-11-21; `scripts/measure_satellite_boundary.py` now writes them |
| `web/public/data/satellite/student_weights.json` (Round 86, added to this register 2026-11-21) | **CC BY 4.0** | The satellite student's fitted weights, fitted on OPS-SAT-AD (CC BY 4.0, attribution only, so publishing fitted weights raises no reciprocity question); the file names the licence and the credit |
| `web/public/data/satellite/vus_pr.json` (Round 86; its credit added 2026-11-21) | figures computed from **CC BY 3.0 IGO** data | VUS-PR and related figures of the Telemanom model's scores over ESA-ADB Mission1 channels 41-46: no row of the corpus. Credited, as the page's other aggregate cards credit theirs, by an `attribution` object naming ESA-ADB, its Zenodo record, the licence and the DMLR citation, which `scripts/measure_satellite_vus_pr.py` now writes |
| `web/public/data/satellite/thresholds.json` (Round 86, batch 6) | **CC BY 3.0 IGO**, aggregates | The pre-registered threshold comparison of the satellite forecaster on ESA-ADB (Mission1 channels 41-46): seven rules' corrected event-wise F0.5 with their tp, fp and fn on the test period's 29 anomalies, the share of steps each flags and the shared score's VUS-PR, copied from `docs/measurements/satellite-thresholds-2026-11-25.json` by `scripts/export_satellite_thresholds_card.py`; ESA-ADB's credit travels in the file, as in `vus_pr.json` |
| `web/public/data/satellite/jinan1_pass.json` (Round 86, batch 6) | **CC BY 4.0** | Jinan-1's 25 September 2022 pass from the source data of Li et al., 'Microsatellite-based real-time quantum key distribution', Nature 640, 47-54 (2025), Zenodo 14732295 (creator Liao, Sheng-Kai, credited as the record names him; CC BY 4.0 in the record, read 2026-11-25; each file checked against its MD5): per second, the slant range and the counts less the background (Fig. 4b) and the key block's QBER (Fig. 4c), over the 353 link seconds, beside this project's model figures. A post-hoc comparison (`scripts/measure_jinan1_pass.py --post-hoc`, the pre-registration's addendum 2, `references/satellite-jinan1-pass-preregistration.md`); the file carries the credit and the changes |
| `web/public/data/satellite/jinan1_pass_v2.json` (Round 86, batch 8) | **CC BY 4.0** | The Jinan-1 pass's second analysis (`references/satellite-jinan1-pass-v2-preregistration.md`): figures computed from the same source data (Li et al., Nature 640, 47-54, 2025; Zenodo 14732295, creator Liao, Sheng-Kai) and this project's model, credited in its `attribution` object; no per-second row |
| `web/public/data/telecom_nidd/dirichlet.json` (Round 86, batch 8) | **CC BY 4.0** | 5G-NIDD federated over eight Dirichlet-split clients with a 1D-CNN baseline (`references/telecom-nidd-dirichlet-preregistration.md`): figures computed from 5G-NIDD, credited in its `attribution` object; no flow |
| `web/public/data/telecom_nidd/clean_protocols.json` (Round 86, batch 9) | **CC BY 4.0** | The 5G-NIDD models under leakage-aware protocols (`references/telecom-nidd-clean-protocols-preregistration.md`): figures computed from 5G-NIDD, credited in its `attribution`, and the cross-testbed figures from NetsLab-5GORAN-IDD (Zenodo 18923275, CC BY 4.0), credited in its own block; no flow, threshold or weight; written by `scripts/export_nidd_clean_protocols.py` from `docs/measurements/telecom-nidd-clean-protocols-2026-11-27.json` |
| `web/public/data/telecom_nidd/copies.json` (Round 86, batch 37) | **CC BY 4.0** | C9, the 5G-NIDD test flows that repeat a training flow exactly (`references/telecom-nidd-copies-preregistration.md`): figures computed from 5G-NIDD, credited in its `attribution`; no flow, no feature value. Written by `scripts/export_telecom_nidd_copies.py` from `docs/measurements/telecom-nidd-copies-2026-12-06.json` and, since batch 38, C9c's figures from `docs/measurements/telecom-nidd-dedup-resplit-2026-12-06.json`. |
| `web/public/data/medical/busbra_external.json` (Round 86, batches 13 and 14) | **CC BY 4.0** | The BreastMNIST models on BUS-BRA (`references/medical-busbra-external-test-preregistration.md`) and, since batch 14, on BrEaST-Lesions-USG (`references/medical-breast-framing-normalisation-second-site-preregistration.md`): aggregate figures computed from BUS-BRA (Zenodo 8231412), credited in its `attribution` with the article its LICENSE.txt asks work using it to cite, and from BrEaST-Lesions-USG (TCIA, doi 10.7937/9WKK-Q141), credited in `second_site.attribution` with TCIA's data citation; no image or per-patient figure; since batch 14 also the BUSI-crop students' figures on those sites (aggregate AUCs; no BUSI data); written by `scripts/export_outside_data_cards.py` from `docs/measurements/medical-busbra-external-2026-11-28.json`, `docs/measurements/medical-busi-crop-students-2026-11-29.json` and `docs/measurements/medical-breast-framing-normalisation-second-site-2026-11-28.json` |
| `web/public/data/satellite/satqkd_check.json` (Round 86, batch 13) | **CC BY 4.0** | SatQuMA's key lengths recomputed and this project's bound on the same pass (`references/satellite-satqkd-key-length-preregistration.md` and its addendum): figures from SatQKD_sim_data (Zenodo 8101679), credited in its `attribution`; no row; written by `scripts/export_outside_data_cards.py` from the three records `docs/measurements/satellite-satqkd-key-length-2026-11-28.json`, `...-b-prime-2026-11-28.json` and `...-b-double-prime-2026-11-28.json` |
| `web/public/data/telecom/pfcp_held_out_day.json` (Round 86, batch 13) | **CC BY 4.0** | A PFCP attack detector on attack days it never saw (`references/telecom-pfcp-held-out-day-preregistration.md`): aggregate figures computed from the 5GC PFCP Intrusion Detection Dataset (Zenodo 7888347, doi 10.21227/e0gj-ev03), credited in its `attribution`; no flow; written by `scripts/export_outside_data_cards.py` from `docs/measurements/telecom-pfcp-held-out-day-2026-11-29.json` and the audit record `telecom-pfcp-audit-app-layer-normal-only-2026-11-29.json` |
| `web/public/data/telecom/pfcp_datasets_audit.json` (Round 86, batch 16) | **Per dataset**: Apache-2.0 (5G-Attacks), MIT (SAGE-5GC), GPL-3.0-or-later (CTD5G, a software licence on a data deposit) | Three more 5G-core PFCP datasets audited (`references/telecom-5g-attacks-pfcp-preregistration.md`, `references/telecom-sage5gc-own-code-preregistration.md`, `references/telecom-ctd5g-pfcp-structure-preregistration.md` and its post-hoc addendum): aggregate figures only, each dataset credited in `attribution` with its download, citation and licence; no packet, address, row or file is shipped; written by `scripts/export_outside_data_cards.py` from the committed records. |
| `web/public/data/telecom/honest_data_checks.json` (Round 86, batch 42) | **CC BY 4.0** | Batch 41's three checks on honest data (`references/telecom-qkd-honest-false-alarms-preregistration.md`, `references/telecom-qkd-detector-qber-shift-preregistration.md`, `references/telecom-nidd-pq-tls-flows-preregistration.md`): aggregate figures computed from the IrelandQCI QKD characterisation and coexistence measurements (Zenodo, doi 10.5281/zenodo.21792844), credited in its `attribution`, and from this project's own loopback TLS flows (no outside data); no row, capture or flow is shipped; written by `scripts/export_outside_data_cards.py` from `docs/measurements/irelandqci-honest-false-alarms.json`, `docs/measurements/telecom-qkd-detector-qber-shift.json` and `docs/measurements/nidd-pq-tls-flows.json` |
| `web/public/data/satellite/qsdc_models.json` (Round 86, batch 42) | **CC BY 4.0** (both papers') | Three QSDC models kept off the downlink figure (`references/satellite-qsdc-zaunders-preregistration.md`, `references/satellite-qsdc-zhang2022-preregistration.md`, `references/satellite-qsdc-qmf-frames-preregistration.md`): figures computed by this project's code from the stated equations and values of Zaunders et al., arXiv:2612.07575 (2026), and Zhang et al., Light Sci. Appl. 11, 83 (2022), each credited in `attribution`; the two-way gain and gap are inferred, not stated; no figure or table of either paper is reproduced; written by `scripts/export_outside_data_cards.py` from `docs/measurements/satellite-qsdc-zaunders.json`, `docs/measurements/satellite-qsdc-zhang2022.json` and `docs/measurements/satellite-qsdc-qmf-frames.json` |
| `web/public/data/medical/nodule3d_reporting.json` (Round 86, batch 8) | **CC BY 3.0** (LIDC-IDRI's) | The 3D nodule student at each step (`references/medical-nodule3d-reporting-preregistration.md`): figures over the test part, credited in its `attribution` object; no crop, scan or patient |
| `web/public/data/defi/qcnn_comparison.json` (Round 86, batch 8) | **CC BY 4.0** | The DeFi QCNN's pre-registered comparison (`references/defi-qcnn-aave-v3-preregistration.md`): figures from Spadea and Seneviratne's Aave v3 data, credited in its `attribution` object; no row, account or identifier |
| `web/public/data/defi/defi_qcnn.json` (Round 86, batch 8) | **CC BY 4.0** | The DeFi QCNN the pre-registration's two criteria admit to the page (`scripts/export_defi_qcnn.py`): the seed's fitted weights and tree network, and 4,096 of the test window's borrows drawn uniformly at seed 0, each its eight standardised inputs (clipped at 10) and the label computed here, with the sample's average precision for the tab's re-score. Spadea and Seneviratne's Aave v3 data, credited in the file with the licence, its link and the change; no account, transaction or other identifier |
| `web/public/data/satellite/satellite_qcnn_opssat.json` (Round 86, 2026-11-24) | **CC BY 4.0** | The satellite QCNN's data for its card: OPS-SAT-AD's test partition, all 529 segments, eight of the 19 published per-segment features at full precision with the published labels, beside the circuit's fitted weights and its tree network. The file carries the licence, its link, the credit and the change note (`scripts/export_satellite_qcnn.py`) |
| `web/public/data/satellite/satellite_qcnn_esa.json` (Round 86, 2026-11-24) | **CC BY 3.0 IGO** | The satellite QCNN's data for its card on ESA-ADB Mission1: the first 8,192 test windows from 2007-01-01, eight statistics a window computed from channels 41-46 (`scripts/data/esa_qcnn_windows.py`), with the window labels derived from ESA-ADB's Anomaly annotations, beside the circuit's fitted weights and its tree network: values derived from the corpus, not its raw samples. The file carries the licence, its link, the credit (ESA-ADB, Zenodo 12528696) and the change note |
| `web/public/data/medical/fedheart_dp_sweep.json` (Round 86; its credit added 2026-11-21) | figures computed from **CC BY 4.0** data | The medical DP card's band: accuracy of the federated heart model over 20 draws of its noise per epsilon, from UCI Heart Disease (the corpus of `heart_disease_sites.json`): no row of the corpus. Credited by an `attribution` object, which `scripts/measure_fedheart_dp_sweep.py` now writes |
| `web/public/data/medical/square_student_sets.json` (Round 86, 2026-11-23) | figures computed from **CC BY 4.0** data, as MedMNIST asserts it (the BUSI authors publish no licence; section 1) | The square student's three CKKS parameter sets, A, A2 and B: the largest and median absolute decrypted-logit error, the seconds per image and the ciphertext sizes over the 156 BreastMNIST test images, copied from `docs/measurements/medical-square-student-2026-11-19.json` by `scripts/export_square_student_sets.py` for the medical page's plot: no image or logit of the corpus. Credited by an `attribution` object (MedMNIST v2 and v1 and the BUSI article, with the licence as MedMNIST asserts it) |
| `models/medical_lidc_nodule3d_square_student/weights.json`, `web/public/data/medical/nodule3d_square_student.json` (Round 86, 2026-11-25) | **CC BY 3.0** | The 3D nodule student's folded weights, trained on LIDC-IDRI's training patients, and its card's data: twelve test nodules (the first six labelled malignant and the first six benign in the cluster records' order, fixed before any model was trained), each a 28 mm cube at 1 mm resampled from its series by trilinear interpolation, clipped to [-1000, 400] HU and scaled to uint8, with its readers' count and median rating; no whole scan and no patient or series identifier. The web file carries the licence, its link, the credit, the change note and the Data Usage Policies' link (`scripts/export_nodule3d_student.py`) |
| `web/public/data/medical/cxr_head.json` (Round 86, added to this register 2026-11-21) | **NIH ChestX-ray14 terms** | The chest X-ray network's own last layer (`fc.weight`, `fc.bias`), read unchanged from the published `model.safetensors`: fitted numbers, carried under NIH's terms (no restriction on use; the download link, the citation and an acknowledgement of the NIH Clinical Center asked), which the file states |
| `web/public/data/finance/degree-f1.json` (Round 86, added to this register 2026-11-21) | **CDLA-Sharing-1.0 (SHARE-ALIKE)** | Counts of HI-Small's test-window transfers and laundering labels by the receiver's in-degree, and the F1 of model scores on them: aggregates of the corpus, carried under its licence with the credit and the change note, as the finance page's other AMLworld files are |

> **Generated data and the weights fitted on it are Apache-2.0, the repository's licence.** No
> third-party terms attach to the rows `qsh.qml_ids.attacks` writes or to the weights fitted on them,
> and the repository grants them under its own licence: the registry records the synthetic telemetry
> as `Apache-2.0`, each file above states it (a `licence` field with its link, or the weights'
> `provenance`), and the `qsh-telecom-qml-ids` and `qsh-telecom-ids-ckks-student` Hub cards name it as `license: apache-2.0`.

> **Resolved in Round 86's batch 6:** the finance QCNN is now the AMLworld circuit of the pre-registered comparison
> (CDLA-Sharing-1.0, Results), so the exception below no longer applies to any shipped weights; it is kept as the record
> of why the PaySim circuit was licensed as it was. **Until then the finance QCNN was trained on PaySim, which section 2
> says the published models are not - and that was a real tension, recorded rather than smoothed over.** The rule above exists because
> ShareAlike propagation from a training set to model weights is legally unsettled, so AMLworld,
> whose licence answers the question in its own text, is the corpus every **published** finance model
> uses. The PaySim QCNN could not follow that rule without breaking a different one. Its four inputs were the
> demo pipeline's model columns - `amount`, `cross_border`, `night_tx`, `new_payee` - which is what the browser then fed it. Two of the sample's other columns, device_risk and geo_mismatch, are computed from PaySim's balance columns, which the dataset's description says must not be used for fraud detection; from its Round 84 retrain that artifact read the four columns the linear model read, and neither of those two.
> AMLworld reached the browser as 114 z-scored graph features, a different space entirely. Training on
> AMLworld and serving PaySim-shaped inputs would have reintroduced precisely the feature-space mismatch
> that made the first trained QCNN meaningless, where seven of eight features pinned to -1. Between
> shipping a model that cannot work and accepting a ShareAlike obligation, the second is the smaller
> problem.
>
> So the obligation was accepted rather than argued away. Those weights were offered under **CC BY-SA
> 4.0**, not the project's Apache-2.0, exactly as the bundled PaySim rows in section 2 are. They were
> **deliberately absent from the Hugging Face publication path** - `models/metrics.json` had no
> `qcnn` entry and no publish script referenced one - so the boundary held was that PaySim
> derivatives stayed inside this repository and its demo, under the source licence, and were never
> published as standalone model artefacts. No PaySim-trained weights ship since Round 86's batch 6; the PaySim
> sample itself still ships, under CC BY-SA 4.0 (section 2).

**`docs/measurements/`** holds this repository's measurement records, under its Apache-2.0 licence: figures, model outputs and split identifiers (LIDC-IDRI's published patient IDs among them), and no third-party data rows. Where a record's figures come from a third-party corpus, that corpus's row in section 1 names it, and records such as the chest X-ray federation's, the murmur study's and D1's also carry the credit in an `attribution` object.

**`/feeds/`** holds the regulatory clock as an Atom feed and a JSON Feed (`feeds/regulatory-clock.atom` and `feeds/regulatory-clock.json`), which every build writes from `web/src/lib/regulatoryClock.ts` (Round 86, batch 24, N1; not in git). Their text is this repository's own and is dedicated to the public domain under CC0 1.0, as each feed states; the dedication covers only that text. The entries summarise public instruments, quote a few words of them and link to their primary sources, which remain their issuers'. Each entry is dated by the day its row last changed, which `tests/fixtures/regulatory_clock_fingerprints.json` holds to the row's text.

## 2c. What the licences ask of shipped files, and where each file carries it

Read at the licence texts on 2026-10-30. Every licence here except CC0 asks for more than a name when
its data is shared: a link to the licence (or its text), the credit the creator asks for, and a note
of the changes. A shipped file travels alone, to the Hub and out of it, so each carries them itself:

| Licence | Asks for, when its data is shared | Shipped files it covers | Where the file carries it |
|---|---|---|---|
| CC BY 4.0 (section 3(a)) | credit as the creator asks, the licence's text or a link to it, and a note of any changes | WDBC sample and overlay; BreastMNIST (as MedMNIST asserts it), OPS-SAT-AD and 5G-NIDD evaluation samples; the 5G-NIDD excerpt the walkthrough reads (`walkthroughs/public/nidd_copies_excerpt.json`); OPS-SAT-AD overlay and anomaly-demo segments; medical QCNN weights | the samples' and overlays' `licence_url`, `attribution` and `modifications` fields (UCI's order and year for WDBC, MedMNIST v2 and v1 and the BUSI article for BreastMNIST, the OPS-SAT-AD dataset record); the QCNN weights' `provenance` (link and UCI's credit) |
| CC BY-SA 4.0 (sections 3(a) and 3(b)) | as CC BY, and adaptations under CC BY-SA 4.0 or a compatible licence | PaySim sample (`paysim_sample.tsv` and `.json`) | the JSON's fields; the TSV's header lines (licence and link, credit, changes) (no PaySim-trained weights ship since Round 86's batch 6) |
| CC BY 3.0 IGO (section 4) | the licence or its URI with every copy, the credit, and changes identified | ESA-ADB evaluation samples (the forecaster's 128 windows and its student's stretch) and the satellite page's ESA-ADB QCNN file; its VUS-PR and threshold records carry the credit | each sample's and file's `licence_url`, `attribution` (the DMLR 2026 paper and the Zenodo record) and `modifications`; the records' `attribution` |
| CC BY 3.0 (section 4; LIDC-IDRI, on TCIA) | the licence or its URI with every copy, the credit, and changes identified | the 3D nodule student's evaluation sample (twelve test nodules) and the medical page's two nodule files | each file's `licence_url`, `attribution` and `modifications` |
| NIH's terms for ChestX-ray14 (no restriction on use; credit requested) | the credit | the chest X-ray model's evaluation sample and the medical page's head and federation files | each file's `licence_url` and `attribution`, or the federation file's `attribution` |
| CDLA-Sharing-1.0 (sections 3.1 and 3.3) | the same agreement, prominent notices on changed files, preserved credit, and the agreement's text, name or link | AMLworld evaluation samples, the finance MLP's and compact GNN's `weights.json` fixture rows, the finance overlay, `finance/student_heldout.json`, `finance/transaction_graphs.json`, and the QCNN's input rows, `web/public/data/finance/qcnn_heldout.json` and `data/finance/qcnn_heldout.json` | each file's `licence`, `licence_url`, `attribution` and `modifications` |
| CC0 1.0 | nothing; gnomAD's terms add one condition, no attempt to re-identify participants | gnomAD frequencies and the genomics overlay | the overlay, and the `_source` of the three caches, the active `gnomad_af_pgs000783.json`, its source `gnomad_af_pgs000072.json` and the retired `gnomad_af.json` |
| CC BY 3.0 IGO (PGS000783's publication, whose terms ask for credit to the World Health Organization and reserve any other use of its name or logo), with the PGS Catalog's EMBL-EBI Terms of Use; IGSR's disclaimer (1000 Genomes, no licence) | the credit, the licence's URI and a credit for the use; the PGS Catalog's citation; the 1000 Genomes consortium paper; BCAC's meta-analysis, credited | PGS000783 weights (scoring file, browser payload, `weights.json`, the locus file `pgs000783_loci.json`); the 1000 Genomes dosage slices | the browser payload's `attribution`, `genotypes_attribution`, `licence_url` and `modifications`; the scoring file's first line and the dosage files' headers |
| CC BY 4.0 (PGS000072's publication, retired) | credit, the licence link and a note of changes | PGS000072's scoring file and its retired payload and locus file, none served | the scoring file's first line; the retired files' `attribution`, `licence_url` and `modifications` |
| Apache-2.0 (section 4) | a copy of the licence, and the notices kept | the telecom data and weights generated here (section 2b) and the telecom QML evaluation sample | each file's `licence` and `licence_url`, or the weights' `provenance` |

The change notes record a few kinds of change: rows drawn from a held-out split or rebalanced by
class, a subset of columns, standardised, resized or rounded values, computed features, and a recoded
binary label. Each Hub card names its licence by the Hub's identifier where one exists
(`cc-by-4.0`, `cc-by-3.0` for the 3D nodule student's LIDC-IDRI, `cdla-sharing-1.0`, `apache-2.0`), and otherwise
as `license: other` with a name and a `license_link`: `cc-by-3.0-igo` (ESA-ADB), `cc-by-4.0-asserted-by-medmnist`
(BreastMNIST's CC BY 4.0, as MedMNIST asserts it) and `nih-chestx-ray14-terms` (NIH's terms for ChestX-ray14, linked
to its download site). The two BUSI-crop students' cards, private on the Hub, name `training-data-without-a-licence`
and give no link (`models/*/README.md`).

OPS-SAT-AD is cited as version 1 (Zenodo record 12588359), the version whose rows these files ship;
the concept DOI 10.5281/zenodo.12588358 now resolves to version 2 (record 15108715), whose files
differ and whose MIT notice would have to travel with them if they were ever used.

## 3. Telecom's QKD-layer detector has no real dataset in the demo, and says so

**The reason stated here was wrong, and it is corrected rather than quietly swapped.** Every earlier
revision opened *"No commercial-OK real network-attack corpus exists"*, resting on UNSW-NB15
requiring the authors' agreement for commercial use and the CIC-IDS family being research-use. The
first holds; the second holds only for CIC-IDS2017, whose pages disagree (section 1), because
CSE-CIC-IDS2018's own page grants redistribution, republication and mirroring in any form with a
citation and a link to its AWS registry page. And the sentence generalised them into a claim about
the whole field, which 5G-NIDD falsifies: CC BY 4.0, Open, section 1. Nothing ships from
CSE-CIC-IDS2018; it is a second commercially usable real network-attack corpus beside 5G-NIDD. The
narrower statement that survives is the real reason and always was - **no public corpus of real QKD-layer
attacks was found**, because producing one needs a physical QKD testbed under attack; the nearest record,
anomalies on an experimental QKD receiver (arXiv:2508.12749), states no data release. Until 2026-11-22 this
sentence said no such corpus *exists*, the claim the registry, the bundled files and the telecom cards
dropped on 2026-11-08. 5G-NIDD is network-layer traffic and a different problem,
not a substitute for QKD-layer attacks, so adopting it changed what this project may publish without changing
what the QKD-layer detector runs on. The telecom page does also score 5G-NIDD's real flows, beside that detector:
it ships them in `web/public/data/telecom_nidd/` (section 2b), and its 5G-NIDD path encrypts the square network on
2,048 of them. The QKD-layer detector therefore uses **synthetic**
telemetry whose class structure follows Al-Kuwari et al., arXiv:2509.14282, **16 Sep 2025** (later in *IET Quantum Communication* 7(1), e70028) - **8 classes = 7 attack types + normal traffic**, not "eight attack scenarios". The run logs
this as synthetic; it is never presented as measured on real traffic.

## 4. Genomics - the strictest case

- **Published evaluation samples (`models/*/eval_sample.json`), committed and redistributed.** Each
  model's held-out sample ships inside that model's own Hugging Face repo at the same pinned
  revision as the weights, so a sample can never be paired with a different revision of the model it
  scores; all twenty-one repos ship one, the satellite student's a stretch of a timeline, the compact GNN's the
  16 rows its weights carry, the 3D nodule student's the twelve crops its card runs and the federated 5G-NIDD
  model's the 2,048 held-out flows the telecom page scores, as raw values. They carry their source
  corpus's licence: AMLworld under CDLA-Sharing-1.0, BreastMNIST
  under CC BY 4.0 **as asserted by MedMNIST, the BUSI authors publishing no licence of their own** (see the
  medical rows in section 1 - this is the surface where that ambiguity actually binds, because the
  sample is REDISTRIBUTED), ESA-ADB under CC BY 3.0 IGO, OPS-SAT-AD and 5G-NIDD under CC BY 4.0, ChestX-ray14 under NIH's terms, LIDC-IDRI
  under CC BY 3.0, and the telecom QML sample, generated here, under Apache-2.0 (section 2b). Each file states its
  `provenance` (the two IBM GNN samples in an `_about` field), its `licence` and the licence's link (`licence_url`), the credit its licence asks for
  (`attribution`) and how its rows differ from the source (`modifications`); each Hub card names its
  licence by the Hub's identifier where one exists, and by name and link otherwise (section 2c). The
  full corpora are **not** redistributed and are not in this repository.

- **The encrypted-tier students are published too.** `finance_aml.student` (115 params),
  `medical_fl.student` (3226), `medical_fl.square_student` (434), `satellite_comms.student` (294),
  `satellite_comms.opssat_student` (210), `telecom_ids.student` (64) `medical_fl.nodule3d_square_student` (22066, LIDC-IDRI under CC BY 3.0) and `medical_fl.encoder_square_head` (1179250, an encoder the client runs in the clear and a square head under CKKS; also fitted on unlabelled CC BY 4.0 breast ultrasound, credited in its card) are the models sized for CKKS. They are distilled from the teachers on the same corpora and
  inherit the same licences, and their small `weights.json` files are also tracked in git. Which of
  them CKKS evaluates in the browser is in
  [`docs/models-and-benchmarks.md`](docs/models-and-benchmarks.md#which-pages-encrypt).

- **The finance MLP is published too, with rows in its weights.** `finance_aml.mlp_large` is fitted on AMLworld under CDLA-Sharing-1.0, and the weights are Results (sections 1.11 and 3.5). Its `weights.json` also carries 16 held-out rows for checks, which are Data, so that file states the licence, its link, the credit and how the rows differ from the source, as its Hub card does. Its `eval_sample.json`, the teacher's 8,192 rows on the same 114 inputs, is listed with the other evaluation samples.

- **The compact GNN is published too, with rows in its weights.** `finance_aml.gnn_compact` is fitted on AMLworld under CDLA-Sharing-1.0, distilled from IBM's Multi-PNA+EU (Apache-2.0 code, run on this project's windows), and its weights are Results like the MLP's. Its `weights.json` carries the MLP's 16 held-out rows with each one's capped neighbourhood (amounts, currencies, formats and times of up to 16 edges, the accounts named by letters), which are Data, so the file states the licence, its link, the credit and the change notice; its `eval_sample.json` holds the same 16 rows in the layout of the other samples, with the same notices.

- **ImageNet-derived weights: the question was removed, not answered.** An earlier revision of this
  file analysed whether ImageNet-pretrained weights could be redistributed and concluded it could not
  be settled: ImageNet's terms bind "the Database" to non-commercial research and say nothing about a
  model trained on it, while torchvision is BSD-3 for the software and silent on the weights. Rather
  than publish on an open question under an irrevocable grant, the dependency was dropped -
  `medical_fl.resnet18` is now trained from random initialisation.

  The trade was expected to cost accuracy, and one run each said it did not: AUC went from 0.8876 to
  **0.9147**, above the MedMNIST v2 published ResNet-18 baseline of 0.901, while accuracy and macro F1
  each fell about a point. The earlier text predicted "the metric will be lower than 0.878 and that is
  the honest trade", and this paragraph called that prediction wrong. One run each could not settle it.
  Over seven runs of the shipped configuration that differ only in the seed, the AUC averages
  $`0.8761 \pm 0.0218`$, below both 0.878 and 0.901, and only the published run, at seed 42, reaches
  0.901 (`docs/measurements/medical-resnet18-seeds-2026-11-22.json`). Six runs of the pretrained
  variant, taken earlier, averaged $`0.8905 \pm 0.0198`$
  (`references/medical-student-collapse-investigation.md`); the two means are within one standard
  deviation of each other, so these runs do not show whether dropping ImageNet cost AUC. All twenty-one Hub repos, ten teachers, eight encrypted students, the finance MLP, the compact GNN and the federated 5G-NIDD model, are public (the
  Hub's API, 2026-11-22; the 3D nodule student's, staged privately and made public on the owner's approval, 2026-11-25, all nineteen read again that day;
  the federated 5G-NIDD model's the same way, 2026-11-26, all twenty read again that day without a token; the medical client encoder's the same way, 2026-11-30).

- **PGS Catalog is not blanket CC BY 4.0: a score's terms are its publication's.** The scoring-file
  format defines an optional `#license` line, and neither bundled file of the two recent scores has
  one. Each REST record carries the Catalog's pass-through to the EMBL-EBI Terms of Use and asks users
  to observe *"any licensing restrictions set by the authors"*. **PGS000783**, the score since Round
  86's batch 6 (the owner's choice of 2026-11-26), is Kachuri et al., Nat Commun 11:6084 (2020), whose
  article page states **CC BY 3.0 IGO** (read 2026-11-26; Crossref's metadata records CC BY 4.0,
  which the article page does not). Its licence paragraph asks for *"appropriate credit to the World
  Health Organization"* (two authors are at IARC, WHO's cancer agency) and reserves any other use of
  WHO's name or logo to a separate written licence: every credit for the score names WHO, nothing else
  here uses its name, and no credit implies its endorsement (until 2026-11-26 the credit left WHO out).
  The Catalog's method is *"162 variants from Graff et al
  (PGS000072) with inverse variant weights"*: the 162 of PGS000072's 187 variants that reached
  $`P < 5 \times 10^{-8}`$ in the BCAC meta-analysis (Michailidou et al., Nature 551:92-94, 2017),
  each weighted by $`\beta / \mathrm{SE}`$ there, numbers the article publishes in its Supplementary
  Data 1 and the authors deposited in the Catalog. BCAC's term not to repost its summary results to
  a third-party website binds those who download them from BCAC, which this project did not; the page
  credits the meta-analysis all the same (this project's reading of BCAC's page, 2026-11-26, not legal
  advice). The scoring file's `#citation` line names the Nat Commun article. **PGS000072**, retired,
  is Graff et al., Nat Commun 12:970 (2021), **CC BY 4.0** (Crossref `vor` and `tdm`, Europe PMC
  "cc by", read 2026-10-31); its article lists the score's 187 variants in its Supplementary Data 2
  and weights each by the log odds ratio its source GWAS reported, and its scoring file's `#citation`
  line names the article's bioRxiv preprint (doi:10.1101/2020.01.18.911578), for which Crossref and
  Europe PMC record no licence. Each bundled file's first line, written by this project, records its
  score's terms, and `scripts/train/genomics_prs.py` re-reads the active one at run time
  (`audit_licence()`) and **records** it. Hub publication is gated separately, by
  `dataset.publishable` in `src/qsh/models/registry.py`, which `scripts/publish_hf.py` enforces: for
  `genomics.prs` it is `True` (CC BY 3.0 IGO, with the credit), and the model has no Hub repo, so the
  weights ship with the page only.
- **1000 Genomes / IGSR is not public domain.** Verbatim from the
  [IGSR disclaimer](https://www.internationalgenome.org/IGSR_disclaimer): *"restrictions on different
  pieces of data within IGSR and rights claimed on pieces of data vary"* and *"It remains the
  responsibility of users to ensure that their exploitation of the data does not infringe any of the
  rights of third parties."* IGSR asks users to cite the consortium's paper, 1000 Genomes Project
  Consortium, *A global reference for human genetic variation*, Nature 526:68-74 (2015),
  doi:10.1038/nature15393; the genomics payload, the registry's attribution and the active scores' dosage slices'
  headers carry it (the retired PGS000001 matrix and payload, `g1k_dosages.tsv` and `pgs000001_prs_retired.json`, do not). The genotypes are read through the Ensembl REST API's genotype endpoint
  (`scripts/data/fetch_g1k_dosages.py`), which fills in no genotype: 183 of PGS000072's 187 variants
  have a 1000 Genomes phase 3 genotype for every one of the 2,504 individuals, and the other 4 (one
  that Ensembl does not map to GRCh38, two with no 1000 Genomes genotypes there and one with them for
  1,582 individuals) are declared `#unscored` in the dosage files and the payload and left out of
  the score. The 4 are all among PGS000783's 162, so 158 of its variants are scored, with
  PGS000072's columns for them (`scripts/data/derive_g1k_dosages.py`, which copies a column only
  where the two scoring files agree on the rsID, position, alleles and published frequency).
- **What per-sample genotype data this repository does redistribute, stated plainly.** Measured
  2026-10-31 and again 2026-11-26, when PGS000783 became the score, complete:

  | tracked file | individuals | variants | genotype cells |
  |---|---|---|---|
  | `data/genomics/g1k_dosages.tsv` (PRS77, retired score) | 400 | 77 | 30,800 |
  | `data/genomics/g1k_dosages_pgs000072_slice.tsv` (PGS000072, retired; the source of PGS000783's) | 97 | 183 | 17,751 |
  | `data/genomics/g1k_dosages_pgs000783_slice.tsv` (PGS000783, **active**) | 97 | 158 | 15,326 |
  | `data/genomics/pgs000001_prs_retired.json` (retired, **no longer served**) | 30 | 77 | 2,310 |
  | `data/genomics/pgs000072_prs_retired.json` (retired, **no longer served** since 2026-11-26) | 30 | 183 | 5,490 |
  | `web/public/data/genomics/pgs000783_breast_cancer.json` (**active** browser payload) | 30 | 158 | 4,740 |
  | **total tracked** | | | **76,417** |
  | of which **served to browsers** | | | **4,740** |

  All six are effect-allele dosages at published PRS loci for 1000 Genomes samples, and the two
  newest add no individual: PGS000783's slice is the same 97 people as PGS000072's, its payload the
  same 30, at 158 of the same variants. Note the second row of totals: the retired browser payloads
  are not under `web/public/`, so what the public demo actually serves is 4,740 cells - one payload,
  30 individuals, whose 1000 Genomes sample IDs it lists. Tracked-in-git and served-to-the-public are
  different exposures.

  **The budget this section is cited for, now that it exists here.** Three source files -
  `src/qsh/data/loaders.py`, `tests/test_prs_real_genotypes.py` and
  `scripts/data/build_prs_browser_payload.py` - cite "DATA_LICENSES section 4" for a figure of about
  **30,800 genotype cells**, and until now this section stated a shape ($`400 \times 77`$) and made no
  cell-budget argument at all. The authority they appealed to had not been written. It is written now,
  and the reasoning is the one those files assumed: **the unit that matters for redistribution is
  genotype cells, not rows.** $`400 \times 77 = 30{,}800`$ is the slice this section originally justified, so 30,800 cells
  is the per-file ceiling the code holds itself to. The PGS000783 CI slice is 97 individuals (the
  first 48 AFR and the first 49 EUR of the panel in sample-ID order) by 158 variants, $`97 \times 158 = 15{,}326`$
  cells; PGS000072's, the same individuals by 183 variants, $`97 \times 183 = 17{,}751`$.

  This is not a privacy escalation: IGSR describes the samples as "openly consented", its consent items
  include public release of "extensive individual data from the study of the samples (but no individual
  identifiers or medical information)", and the full genotypes are downloadable from IGSR/ENA without
  access control, so a few-hundred-variant subset exposes nothing IGSR does not already publish. The
  sample IDs the payload lists (`HG00103`) are the panel's own public codes, which IGSR publishes beside
  the genotypes, not the individual identifiers that consent item rules out; they make each row
  reproducible from the source (owner's decision 2026-11-05, after reading those pages, and keeping them
  supersedes an early plan's "never publish per-sample genotypes" for this corpus). IGSR names no licence
  instrument: it says the data is "made available according to the Fort Lauderdale Agreement" and is
  "available without embargo", and that users must not infringe third-party rights. It *is*
  redistribution, so the IGSR disclaimer and attribution apply, and it is recorded here rather than
  glossed. Read 2026-11-05: <https://www.internationalgenome.org/sample_collection_principles>,
  <https://www.internationalgenome.org/IGSR_disclaimer/>,
  <https://www.internationalgenome.org/faq/do-i-need-permission-to-use-igsr-data-in-my-own-scientific-research/>.
  The **2,504-individual** matrices used for the ancestry-stratification analysis are deliberately
  **not** committed (git-ignored). `scripts/data/fetch_g1k_dosages.py` regenerates PGS000072's (and
  its CI slice) and `scripts/data/derive_g1k_dosages.py` the active PGS000783's from it. The published
  output is the aggregate per-super-population statistics, and the full PGS000783 matrix, $`2{,}504 \times 158 = 395{,}632`$
  cells, would be about thirteen times the per-file budget for no demo benefit.
- **The browser payload also carries those aggregates (Round 86, batch 6).** Since the page judges a person against
  the 90th percentile of their own super-population rather than a pooled cut
  ([`references/genomics-real-data-2026-11.md`](references/genomics-real-data-2026-11.md)),
  `pgs000783_breast_cancer.json` adds, per super-population over all 2,504 individuals, the count, the mean and
  deviation of the full score, its 90th percentile and its 1st to 99th percentiles, the pooled 90th percentile, and
  each shipped individual's super-population label (IGSR's panel). They add no genotype cell and no individual's
  score, so the cell count above is unchanged; the per-super-population figures are the ones the Models card already
  publishes, which `tests/test_r84_genomics_full_score_in_the_browser.py` holds them to.
- **Model weights carry no genotypes.** The PRS effect weights and the aggregate metrics are tracked
  in git (section 5); nothing genomic is pushed to the Hub: `genomics.prs` has no Hub repo, and the
  genotypes' record (`DS_1000G`) sets `publishable=False`.
- **Nothing openSNP-derived is published.** The archive was CC0 and existing copies remain legally
  usable, but the maintainers deleted it in April 2025 specifically over DNA-misuse concerns. That is
  a request worth honouring regardless of what the licence permits.

## 5. Published model weights

The published models' graphs live on the Hugging Face Hub (repo ids in `src/qsh/models/registry.py`),
pinned by 40-character commit sha, and never in git (`.gitignore` excludes `*.onnx`, `*.safetensors`,
`*.pt`, `*.npy`; CI fails the build if one is staged). Small JSON weight files are a different matter and are tracked in
git: the QCNN angles, the eight Hub students' (the telecom student's also in section 2b), the finance MLP's, the compact GNN's and the federated 5G-NIDD model's `weights.json`, the
finance scorecard, and the PGS000783 effect weights the page scores (158 of them in
`models/genomics_prs/weights.json` and in the browser payload
`web/public/data/genomics/pgs000783_breast_cancer.json`; all 162 in the bundled scoring file). Those
ship under their publication's **CC BY 3.0 IGO** (Kachuri et al., Nat Commun 11:6084, 2020), with
the credit (which names the World Health Organization, as the article's terms ask), the licence's URI and the change note
the payload carries, and with the PGS Catalog's
own terms - the EMBL-EBI Terms of Use: cite the score's publication and use it *"in accordance with
any licensing restrictions set by the authors"* (the PGS000783 record, read 2026-11-26). The score
has no Hub repo. PGS000072's weights, the score until 2026-11-26, stay in its bundled scoring file
and retired payload under CC BY 4.0 (Graff et al., Nat Commun 12:970, 2021). PGS000004 (PRS313) is not shipped: its source paper, Mavaddat et al., *Am. J. Hum. Genet.*
104(1):21-34 (2019), doi:10.1016/j.ajhg.2018.11.002, is published under
**CC BY-NC-ND 4.0** (its version of record, per Crossref, read 2026-10-31), and its weights appear
only in that article's supplementary data. Each repo's model
card carries the dataset, its licence, the measured metrics and the published baseline they are
measured against - including where the model falls short - and names its licence by the Hub's
identifier, or by name and link (section 2c).

## 5b. What the Agentic AI panel downloads

The panel's models are not this project's. The visitor's browser fetches their weights from Hugging Face at the pinned
revision in `web.tfjs_models` and `web.webllm_models`, and this project does not redistribute them. The conversions
carry no licence field of their own, so the upstream model's licence is the one given here, read from each upstream
model's card on 2026-11-05.

| Engine | Model on the panel | Weights fetched from | Upstream | Licence |
|---|---|---|---|---|
| Transformers.js | distilGPT-2 | `Xenova/distilgpt2` | `distilbert/distilgpt2` | Apache-2.0 |
| Transformers.js | Qwen2.5-0.5B-Instruct | `onnx-community/Qwen2.5-0.5B-Instruct` | `Qwen/Qwen2.5-0.5B-Instruct` | Apache-2.0 |
| WebLLM | SmolLM2-360M, q4f16_1 and q4f32_1 | `mlc-ai/SmolLM2-360M-Instruct-*-MLC` | `HuggingFaceTB/SmolLM2-360M-Instruct` | Apache-2.0 |
| WebLLM | Qwen2.5-0.5B, q4f16_1 | `mlc-ai/Qwen2.5-0.5B-Instruct-q4f16_1-MLC` | `Qwen/Qwen2.5-0.5B-Instruct` | Apache-2.0 |
| WebLLM | Phi-3-mini-4k, q4f16_1 | `mlc-ai/Phi-3-mini-4k-instruct-q4f16_1-MLC` | `microsoft/Phi-3-mini-4k-instruct` | MIT |

**Removed: Llama-3.2-1B** (2026-11-05, the owner's choice). The panel offered it with none of what its licence asks. The
[Llama 3.2 Community License](https://www.llama.com/llama3_2/license/) allows commercial use below 700 million monthly
active users, and section 1.b asks anyone making the materials available to supply the agreement, show "Built with Llama",
keep an attribution notice and follow the Acceptable Use Policy. The other four models cover the same sizes without
terms of their own.

**The WebLLM model libraries** (`web/public/webllm/`) are the one part this project does distribute. WebLLM's default
fetches prebuilt ones from `raw.githubusercontent.com/mlc-ai/binary-mlc-llm-libs`, a repository with no licence file, so
`scripts/build_webllm_libs.sh` builds them from MLC-LLM and TVM, both Apache-2.0, at the commits the upstream libraries
name. `MANIFEST.json` beside them records what each was built from, and `/licenses/webllm-libs.txt` ships the licences
and notices of what they link.

## 6. OSS libraries (commercial-OK)

- **node-seal** (MIT) - Microsoft SEAL -> WASM, real in-browser CKKS. **Polytune** + **Garble**
  (sine-fdn, MIT) - real in-browser garbled-circuit 2PC for the non-linear (argmax) layer, both parties
  loopback in one tab, compiled from `wasm/qsh-mpc` with 69 Rust crates whose licences are all permissive;
  their own licence files are collected at build time into `/licenses/qsh-mpc.txt`, which ships with the
  demo. `mpc-framework` + `emp-wasm-engine` + `summon-ts` filled this role until Round 65.
- **Lattigo** v6.2.0 (Tune Insight SA, Apache-2.0, with a NOTICE file) - threshold CKKS and BGV for the medical page's
  encrypted-aggregation comparison (Round 86), compiled from `wasm/qsh-fedthresh` to WebAssembly with Go 1.27.4
  (BSD-3-Clause, whose `wasm_exec.js` ships beside the module). Its non-test packages import testify and go-cmp, so
  ten modules in all are compiled in, every one Apache-2.0, BSD, ISC or MIT; their own licence and notice files are
  collected at build time into `/licenses/qsh-fedthresh.txt`, which ships with the demo.
  From 2026-12-12 the module is built on Lattigo v6.3.0 (2026-12-11; its LICENSE and NOTICE are byte for byte
  v6.2.0's), the release that fixed the Gaussian-sampler defect reported as tuneinsight/lattigo#596;
  `wasm/qsh-fedthresh/go.mod` pins it.
- **onnxruntime-web** (MIT) - runs the published industry models in the browser. Its npm package (1.31.1) ships
  no LICENSE file and declares MIT, so the notice the demo ships quotes the repository's LICENSE. On 2026-11-22
  `github.com/microsoft/onnxruntime` answered 404, as did onnxruntime-genai and the inference examples, while npm
  still served 1.31.1; the notice now cites the Internet Archive's copy of the LICENSE of 2026-10-18, which reads
  MIT, "Copyright (c) Microsoft Corporation". The cause of the 404 was not established.
- **@huggingface/transformers** and **@mlc-ai/web-llm** (both Apache-2.0) - the Agentic AI panel's two engines. Their
  models and the libraries this project builds for one of them: section 5b. Since 0.2.88 web-llm declares its runtime,
  tokenizers and grammar engine as dependencies of their own (**@mlc-ai/web-runtime**, **@mlc-ai/web-tokenizers**,
  **@mlc-ai/web-xgrammar**, all Apache-2.0) with **loglevel** (MIT), so the lockfile installs them; its bundle
  (`lib/index.js`, read at 0.2.89 on 2026-12-04) still carries that code inline under its own notice and imports none
  of them, so the page ships none of the four and the build's notices list web-llm alone, as before.
- **The page's npm packages** - every package the bundle and its workers contain, with its declared licence and its
  licence file's text, is listed in `/licenses/js-bundle.txt`, which `web/vite.config.ts` writes at build time and the
  sidebar's "Open-source notices" links; `web/scripts/check_js_notices.mjs` fails a build whose list misses one of
  the packages the page cannot run without (react, react-dom, react-router, the noble packages, node-seal,
  onnxruntime-web, recharts, @xyflow/react, three, html-to-image, gif.js, Transformers.js and WebLLM) or carries
  fewer than 40. The CycloneDX schemas and the RFC 9964 and RFC 9881 code components the page also ships are not npm
  packages: their notices are in `/licenses/data-notices.txt` (2026-12-06; `tests/test_r86_data_notices_served.py`).
- **The Python walkthrough** (`/walkthrough/`, built into the web image by `scripts/build_walkthrough.py`): Pyodide
  314.0.0 (MPL-2.0, with CPython under the PSF License), marimo 0.26.1's front end (Apache-2.0) and the locked
  wheels, micropip 0.11.1 (MPL-2.0) among them. The build writes `THIRD_PARTY.txt` beside them, naming each work, its
  licence and, for Pyodide and marimo, the source at the exact tag; a pure-Python wheel carries its own source and
  licence text, which is how an MPL-2.0 package among them makes its source available.
- **MCP Python SDK** (`mcp`, MIT) - the quantum-safe MCP server; the official
  **@modelcontextprotocol/server-filesystem** for external-MCP interop, MIT and Apache-2.0 while its
  project moves from one to the other (its repository's LICENSE explains which contributions are under
  which; npm 2.4.1, the version `docker/mcp-fs/` locks since 2026-12-02, declares "SEE LICENSE IN LICENSE" and its
  tarball has no such file, as 2.2.0's and 2.4.0's had none). Installed from a lockfile in the
  full deployment's image (`docker/mcp-fs/`), and started with `npx` elsewhere; not in the demo.
- **IBM/Multi-GNN** (Apache-2.0, at commit `252b025`; the repository ships a LICENSE and no NOTICE file) - the
  official Multi-GIN+EU and Multi-PNA+EU of Egressy et al. (AAAI 2024).
  - It is used to train the finance page's reference models and the compact GNN's teacher, and is not vendored:
    `scripts/train/ibm_multignn/README.md` clones it at that commit.
  - `project_split.patch` and `causal.patch` in that folder carry lines of IBM's code as patch context and as the
    lines they change. That README states each change, as Apache-2.0 section 4 asks of modified files.
  - The trained checkpoints and their ONNX exports carry the same credit on their model cards.
- **PennyLane** (Apache-2.0) - variational quantum layers. The FedAvg and secure-aggregation code is
  this repository's own; **Flower is cited as prior art, not used as a dependency** (the unused `flwr`
  requirement was removed in Round 17).
- **xgboost** (Apache-2.0), **TenSEAL** (Apache-2.0), **OpenFHE** (BSD-2), **MPyC** (MIT),
  **scikit-learn** / **scipy** (BSD-3).
- **QRNG health testing** follows **NIST SP 800-90B section 4** (Repetition Count + Adaptive Proportion on
  raw pre-conditioning samples). SP 800-22 is *not* used for noise-source monitoring: SP 800-90B section 4.1
  states those tests *"will almost always fail, and thus are not useful for monitoring the noise
  source."* The entropy source is a local state-vector measurement simulation. The optional
  **ANU QRNG** API is opt-in, online-only, needs an API key read from QSH_ANU_API_KEY (the current ANU Quantum Numbers API), never used in CI, and subject to the ANU service terms.

### 6b. Conformance test vectors

| Source | Used for | Licence | Note |
|---|---|---|---|
| C2SP/CCTV ML-KEM `modulus/` | FIPS 203 section 7.2 negative vectors, `web/scripts/check_mlkem_modulus_vectors.mjs` | CC0-1.0 | **Vendored** at `web/scripts/vectors/`, 56 KB gzipped, pinned to an upstream commit recorded in `PROVENANCE.txt` alongside per-file SHA-256. Upstream `ML-KEM/README.md`: "All test vectors are made available under the terms of the CC0 1.0." CC0 waives copyright but expressly does NOT grant patent rights. |
| NIST ACVP-Server | FIPS 203 section 7.3 key-check vectors | US Government work, public domain | Not vendored for that check, and not a substitute for the above: its invalid ML-KEM-512 entries are 1216-byte keys against a correct 800, so they test length, not the modulus. |
| NIST ACVP-Server, commit `975de31` | ML-KEM-768 keyGen / encapsulation / decapsulation known-answer test run in the browser (`web/src/lib/netkeys/vectors/mlkem768_acvp.json`, 10 cases) | US Government work, public domain | **Vendored subset**, copied verbatim with per-file SHA-256 in the JSON. Added Round 58. |
| NIST ACVP-Server, commit `975de31` | ML-DSA-65 keyGen and external, pure sigVer known-answer test, run in the browser and by the gate (`web/src/lib/netkeys/vectors/mldsa65_acvp.json`, 25 cases) | US Government work, public domain | **Vendored subset**, copied verbatim with per-file SHA-256 in the JSON. Added Round 86, batch 11. |
| Project Wycheproof (C2SP), commit `65ca494` | ML-DSA-65 verification classes and X25519 low-order points the gate checks the site's libraries against (`web/src/lib/netkeys/vectors/wycheproof_mldsa65_x25519.json`, 29 + 36 cases) | Apache-2.0 | **Vendored subset**, copied verbatim with per-file SHA-256 in the JSON; Apache-2.0 asks for the licence and a notice of changes, which the file's `about` and `source` give (a selection of cases, no value changed). Added Round 86, batch 11. |
| cacophony `vectors/cacophony.txt`, commit `8ee9d41` | the Noise_IKpsk2_25519_ChaChaPoly_BLAKE2s vector the in-browser WireGuard core is checked against (`noise_ikpsk2.json`) | public domain (Unlicense, upstream `LICENSE`) | one vector of the file, with its SHA-256. Added Round 58. |
| PKI Consortium CBOM working group, `pkic/cbom`, commit `1f6288c` | the example policy for NIST IR 8547 (`policy-algorithm-transition.policy.json`, version 0.4) and the classification set it pins (`pkic-example-algorithms.classification.json`, 0.1), which the Validations page's CBOM panel applies to this repository's CBOM (`web/public/cbom/pkic/`); the group's policy, classification and result schemas and a result its evaluator wrote, which `tests/test_r86_pkic_policy.py` holds the page to (`tests/fixtures/pkic-cbom/`) | MIT (copyright 2026 PKI Consortium) | **Vendored** verbatim, each folder with the group's `LICENSE` and a `PROVENANCE.txt` giving the commit and each file's SHA-256; read 2026-12-03. The group marks the policy illustrative and "not advice"; the page shows the policy's own output and no verdict of its own. Added Round 86, batch 24. |
| NIST CAVP SP 800-135 `ikev2.zip` | IKEv2 prf / prf+ / SKEYSEED / key-stream cases (`ikev2_cavp.json`, 6 cases) | US Government work, public domain | Added Round 58. |
| RFC 5903 section 8.1 | the ECP-256 shared-secret example | IETF Trust; code components under Simplified BSD | one worked example. Added Round 58. |
| RFC 9964 Appendix A.2 | the three COSE examples, ML-DSA-44, -65 and -87 from the all-zero seed (the COSE_Key, the tagged COSE_Sign1, its Sig_structure, the signature and the public key), that the C2PA tool's COSE layer is held to byte for byte (`web/src/lib/c2pa/vectors/rfc9964AppendixA2.ts`) | IETF Trust; the Revised BSD License of the Trust Legal Provisions, carried in full in the file with the note TLP section 4 asks for | three worked examples, copied unchanged by a script from the RFC's text, with its SHA-256 and the retrieval date (2026-12-03). Added Round 86, batch 24. The page's minified bundle drops that comment, so the notice is also served in `/licenses/data-notices.txt` (2026-12-06). |
| RFC 9881 Appendix C | for ML-DSA-44, -65 and -87, the seed-only private key (C.1.x.1), the public key (C.2) and the self-signed certificate (C.3) that the C2PA tool's X.509 layer is held to, its TBSCertificates re-encoded byte for byte (`web/src/lib/c2pa/vectors/rfc9881AppendixC.ts`) | IETF Trust; the Revised BSD License of the Trust Legal Provisions, carried in full in the file with the note TLP section 4 asks for | nine worked examples, copied unchanged by a script from the RFC's text, with its SHA-256 and the retrieval date (2026-12-03). Added Round 86, batch 24. The page's minified bundle drops that comment, so the notice is also served in `/licenses/data-notices.txt` (2026-12-06). |
| Ruszczak, Kotowski, Evans and Nalepa, Scientific Data 12, 710 (2025), Table 3 | the thirty OPS-SAT-AD detectors' AUC PR, AUC ROC, accuracy, F1, precision, recall and MCC as printed, which the satellite page plots beside its models (`web/public/data/satellite/opssat_ad_benchmark.json`) | CC BY 4.0 (the article); the metric definitions read from the paper's code, kplabs-pl/OPS-SAT-AD at `1b8cdbae`, MIT | one table, copied as printed and attributed on the card, read at PubMed Central on 2026-12-03. Added Round 86, batch 24. |
| Egressy et al., AAAI 2024 (arXiv:2306.11586v3), Table 2, AML Small HI; Savvidi et al., ACM ICAIF '26 (arXiv:2610.29667v1), Table 2, HI-Small | the minority-class F1s and standard deviations the finance page plots beside its models (`web/public/data/finance/amlworld_hi_small_published.json`) | CC BY 4.0, each (the arXiv records) | two tables, copied as printed and attributed on the card, read 2026-12-03. Altman et al. (arXiv:2306.16424v3) is under arXiv's non-exclusive licence: its rows are not copied from it, and the first paper repeats them. Added Round 86, batch 24. |
| Yang et al., MedMNIST v2, Scientific Data 10, 41 (2023), Table 3, BreastMNIST | the seven methods' AUC and accuracy the medical page plots beside its models (`web/public/data/medical/medmnist_v2_breastmnist.json`) | CC BY 4.0 (the article); the metric definitions read from MedMNIST's code, MedMNIST/MedMNIST at `11d54c2e`, Apache-2.0 | seven rows, copied as printed and attributed on the card, read 2026-12-03. Added Round 86, batch 24. |
| boringtun (Cloudflare), commit `6dcc889`, `boringtun/src/noise/handshake.rs` | the two WireGuard initial-state hash constants used as a NON-authoritative cross-check (`wireguard_initial_state.json`) | BSD-3-Clause, Copyright (c) 2019 Cloudflare, Inc. | two 32-byte values that follow from the WireGuard construction and identifier strings; attributed here although they are facts of the protocol rather than code. Added Round 58. |

Some of the rows above are test data the gate reads from `web/scripts/`, outside `web/public/` and no import target,
so they do not ship; the PKIC policy, the RFC and copied-table rows DO ship, and so do the Round 58 vector files: the Validations page runs them in the visitor's tab, from a chunk loaded only when a check is
run. Full provenance for every one of them: `references/net-key-schedules.md`.

**Why the CC0 set is now redistributed here when it used to be fetched.** The check could not gate
CI while it needed the network, and the only alternative to vendoring would have been to skip on
fetch failure. For this particular check that is worse than not running it at all: it exists to
catch a library that silently accepts malformed encapsulation keys, and it found
`@noble/post-quantum` 0.2.1 accepting all 2,595 of them. A skip-on-error version would have reported
that build clean. CC0 is the one licence class under which vendoring needs no further argument.
`--live` still checks the current published set for anyone who wants it.

### 6a. Git submodules

Two upstream projects are vendored as submodules rather than installed from a package index, and
neither appeared in this document until Round 22 audited them. HEonGPU builds the GPU CKKS backend
(Round 86); hpmpc's matrix multiplication is measured on the CPU and the GPU (Round 86, below). A submodule is a dependency whose
licence and maintenance status travel with the repository, so it belongs here with the rest. This is
the one table of them; `docs/development.md` links here.

| Submodule | Upstream | Used for | Licence | Commercial use | Pinned commit | Upstream default branch | Last push |
|---|---|---|---|---|---|---|---|
| `submodules/HEonGPU` | enCRYPTON-labs/HEonGPU (moved from Alisah-Ozcan/HEonGPU) | the GPU CKKS backend, through `native/heongpu_py` | Apache-2.0 | yes | `837ffc87aa26` (v2.1.1) | `62fa9b9`, 11 commits past the pin (read 2026-11-22) | 2026-11-16 |
| `submodules/hpmpc` | chart21/hpmpc (PIGEON) | recorded measurements of its secret-shared matrix multiplication and convolution on the CPU and the GPU (`scripts/bench_hpmpc_gpu.sh`), built in a clone outside the submodule; no stage or page runs it | MIT | yes | `155c93572d74` | `a6a4a6a`, 2026-10-23, one commit past the pin | 2026-10-23 |

Both are permissive and commercial-OK and neither is archived, read from the GitHub API rather than
assumed, since a submodule silently falling years behind is the failure mode this table exists to
catch. **HEonGPU's pin is its latest release, v2.1.1, 11 commits behind its default branch** (read
2026-11-22); Round 86 moved it from `1928a14bb002`, 156 commits behind, to v2.1.1, the release its CMake
and the binding are written against. Two of the 11 move the GPU libraries HEonGPU builds. One takes
GPU-NTT's fix of a Barrett reduction that shifted a 64-bit word by 64 for a 61-bit modulus, which this
backend's 60- and 40-bit moduli (`FHEConfig.coeff_mod_bit_sizes`) never use. The other takes GPU-FFT
past its fix of a warp-level race in the last stages of the forward transform (`5f2cd2c`), which CKKS
decoding runs and which v2.1.1's GPU-FFT, `b743607`, predates. On this project's GPU, 20,000 decodes
of one ciphertext were bitwise identical and 2,000 fresh encryptions decoded within
$`1.2 \times 10^{-8}`$ of their plaintext (`docs/measurements/heongpu-decode-repeat-2026-11-22.json`),
and `tests/test_r86_heongpu_backend.py` repeats a decode on every run where the module is built, so
the race would be caught if it appeared. **hpmpc's is one commit
behind**: `a6a4a6a` removes a 47,035-line `log.txt` that carried local build paths and changes no
code. Until Round 86 this paragraph said both pins were their upstream heads, which had stopped
being true of both, and until 2026-11-22 it said HEonGPU's was, which had stopped being true on
2026-11-15. Re-check both on each round; the condition to act on is an archived upstream, a
licence change, or a default branch that has not moved in a year.

**What the HEonGPU build links, and what is distributed.** `scripts/build_heongpu.sh` builds a
Python module from the submodule, its own three submodules (`thirdparty/GPU-FFT`, `GPU-NTT` and
`RNGonGPU`, and `GPU-NTT` again inside `RNGonGPU`, all `Alisah-Ozcan` repositories under
Apache-2.0), RAPIDS RMM v26.08.00 and the CCCL and NVTX it pins (fetched by HEonGPU's CMake,
Apache-2.0), NTL 11.5.1 (LGPL-2.1-or-later, downloaded by the script and checked against a SHA-256,
then linked statically), and the system GMP (LGPL-3.0-or-later or GPL-2.0-or-later, linked
dynamically). The LGPL's conditions attach to conveying the module, and this repository conveys
only the binding's source and the build script: the module stays in `native/heongpu_py/build/`,
which `.gitignore` and `.dockerignore` exclude, and no image or release carries it.

**The hazard is one level down, and it is an ABSENT licence rather than a restrictive one** (checked
2026-08-10). `hpmpc` declares two submodules of its own:

| Path | Upstream | Licence |
|---|---|---|
| `nn/PIGEON` | `chart21/flexNN` | MIT |
| `nn/Pygeon` | `chart21/pygeon` | **none - all rights reserved by default** |

A repository with no licence file grants no permissions at all, which is a stronger restriction than
GPL, not a weaker one. `chart21/pygeon` holds PyTorch export and training scripts and is not needed
by anything here.

**Neither nested submodule is populated in this checkout**, so nothing unlicensed is present today.
The exposure is a future `git submodule update --init --recursive`, which would fetch it silently -
and this project's rule is commercial-OK-only. Recorded because the failure mode is a routine command
rather than a decision, and because absent licences do not appear in any scanner: an automated
licence check looks for a restrictive SPDX identifier and finds nothing, which reads as clean.

**Do not initialise submodules recursively from this repository's root.** `--init` without
`--recursive` is sufficient for hpmpc. `scripts/bench_hpmpc_gpu.sh` needs one of the pair, `nn/PIGEON` (chart21/flexNN,
MIT; hpmpc pins `09ee6ba` of 2025-04-18, behind its `hpmpc` branch's `7a1ca4c` of 2025-09-02, and the repository was
last pushed 2026-10-06, read 2026-11-06), whose headers its benchmark includes: it initialises that one path by name,
in its own clone outside the submodule, and stops if `nn/Pygeon` is populated. It also fetches CUTLASS at a pinned tag
(v4.8.1, BSD-3-Clause, headers only) to compile hpmpc's GEMM and convolution objects. Nothing it builds is distributed.
HEonGPU is the exception, because it does not build without its own submodules:
`scripts/build_heongpu.sh` runs `--init --recursive` inside `submodules/HEonGPU` only, where every
nested repository is Apache-2.0, and never at the root, where it would also fetch `nn/Pygeon`.

## 7. Rejected as NOT commercial-OK

- **DESILO** `desilofhe` - non-commercial licence (removed Round 4).
- **IBM `snapml`** (Graph Feature Preprocessor) - **Proprietary**. This is why the finance model
  reimplements the documented graph typologies instead of using the published GFP, and why it scores
  below the published baseline. The gap is reported rather than closed by taking the dependency.
- **Bank Account Fraud** suite - CC BY-NC-SA 4.0 on its authors' Kaggle listing, non-commercial either way (this file said
  CC BY-NC-ND until 2026-12-03); **IEEE-CIS** - restrictive Kaggle terms.
- **UNSW-NB15** - commercial use requires the authors' agreement.
- **NSL-KDD** - a 1999-derived corpus that no longer reflects current traffic. Its licence is not the reason: the
  Canadian Institute for Cybersecurity allows redistribution in any form with a citation (read 2026-12-03; this file said
  research-only until then); listed so the record of what was considered is complete.
- **Zama tfhe-rs / Concrete** - BSD 3-Clause Clear, whose patent grant is expressly withheld (read at the primary source 2026-08-11, `references/REFERENCES.md`).
- **QKDNetSim** - **GPL-2.0** (strong copyleft), so it is not listed as a commercial-OK reference
  implementation.
- **CERBSim `webgpu`** (PyPI `webgpu` 1.8.0, 2026-10-21; github.com/CERBSim/webgpu) - **LGPL-2.1-or-later**, the
  licence its `pyproject.toml` declares, with the LGPL 2.1 text as its `LICENSE` (read 2026-11-06). Declined by the
  owner on its licence (Round 40), by the reasoning QKDNetSim takes one step weaker: the demo conveys its bundle to
  every visitor, section 6 is the permissive set, and an LGPL library inside that bundle would carry its
  conditions, LGPL-2.1 section 6's among them (a user must be able to relink the work with a modified library), to
  every page load. The licence is what declines it, not the design: its documentation says scenes "serialize to
  standalone HTML files with a built-in JavaScript WebGPU engine. No Python runtime needed in the browser", which is
  the property this project's client-side rule asks for. Nor does anything need it: the pages' 3-D views draw with
  three.js (0.186.1, MIT), loaded only where drawn. *Reopens if* it is relicensed under a permissive licence, or a page
  needs what three.js cannot draw and the register records how the bundle would meet LGPL-2.1 section 6 (loading the
  library as its own file, which section 6(b) allows, is one way).

### Real laundering-labelled corpora, checked 2026-11-22

The finance cards said no commercial-OK corpus of real laundering transactions *exists*, the form the correction of
2026-11-08 removed from the QKD-attack claim. Each corpus below was read at its own record on 2026-11-22; nothing was
downloaded, and none is used.

| Corpus | What it is | Licence | Why not used |
|---|---|---|---|
| Elliptic (Weber et al., 2019; Kaggle `ellipticco/elliptic-data-set`, 0.70 GB) | *"a transaction graph collected from the Bitcoin blockchain"*, licit against illicit (scams, malware, ransomware, Ponzi schemes and more), not laundering as such | CC BY-NC-ND 4.0 | NonCommercial and NoDerivatives |
| Elliptic2 (Bellei et al., arXiv:2404.19109; Kaggle `ellipticco/elliptic2-data-set`, 88.25 GB) | 122K subgraphs, the suspicious ones *"indicative of money laundering"* | CC BY-NC-ND 4.0 | The same; the data page its code repository links now redirects to the provider's home page |
| BABD-13 (Kaggle `lemonx/babd13`) | Bitcoin address behaviour, one class money laundering | CC BY-NC-ND 4.0 | The same |
| Ethereum phishing transaction network (XBlock, Chen et al. 2019; Kaggle `xblock/ethereum-phishing-transaction-network`) | phishing labels; the real-data set of Egressy et al., whose Multi-GNN the finance page runs (*"Since banks do not release their data, we turn to cryptocurrencies"*) | Kaggle: "Unknown" | No grant (section 8's rule) |
| Corporate bank accounts (arXiv:2507.08835; Kaggle `haroldg/time-series-of-transactions-money-laundering`, 2.32 GB) | *"anonymised 3-month transaction time-series (corporate bank accounts), labelled for anti-money-laundering (AML) research"*, released after a differential-privacy mechanism at $`\epsilon = 1`$ and a PCA projection | GPL 3 | Copyleft, outside section 6's permissive set as QKDNetSim's GPL-2.0 is, and whether it reaches trained weights is unsettled; on the owner's choice of 2026-11-22, a local comparison that is never published, after its own download approval |

Three real corpora under CC BY 4.0 carry related labels rather than laundering ones. On the owner's choice of
2026-11-22 they are external checks of the approach, never replacements for AMLworld: BitcoinHeist (UCI dataset 526,
DOI 10.24432/C5BG8V, 110.7 MB, ransomware families against "white" addresses) and BitcoinTemporalGraph (Figshare, DOI
10.6084/m9.figshare.26305093.v3, 17.39 GB, a Bitcoin value-transfer graph with about 100,000 labelled addresses), both
fetched on that approval to directories outside the repository, where nothing derived from a row is committed
(BitcoinHeist's aggregate result is in `docs/measurements/`); and BitFraud (Zenodo record 24170215, published
2026-11-12), watched because its files are restricted during review. Sources, and what was and was not verified:
[`references/aml-real-data-2026-11.md`](references/aml-real-data-2026-11.md).

### Removed from this list: 5G-NIDD, whose rejection is withdrawn

**5G-NIDD** was listed above as NOT commercial-OK from 2026-08-05 until Round 47. That entry is
withdrawn and the dataset now appears in **section 1** as usable, CC BY 4.0, `access_type: Open`,
adjudicated at the authors' repository of record (Fairdata/Metax, DOI
10.23729/e80ac9df-d9fb-47e7-8d0d-01384a415361). The old reasoning was that secondary sources
reporting CC BY 4.0 cannot carry a commercial-OK policy while IEEE DataPort marks the dataset
subscription-required and names no licence. The principle was right and its application was
inverted: the Metax record is the primary source and the IEEE DataPort listing is the mirror, so the
adjudication rejected the dataset on the weaker of the two pieces of evidence and called that
caution. A rejection is not automatically the safe answer - it is a finding, and it needs a primary
source exactly as a permission does.

This note stays instead of the deleted bullet because a reader who acted on the rejection needs to
meet the correction where they met the error. It is the third correction of this shape in this file -
CIC-IDS2017's "states no licence at all" was too strong (section 1), and the QHE reference PDF was
swapped for its CC BY journal version rather than dropped (section 8) - and all three failed the same
way: a first source was read, no grant was found in it, and "not found here" was recorded as "not
granted anywhere".

## 8. Bundled reference PDFs (committed, redistributed verbatim)

Every **tracked** PDF under `references/` is handed to anyone who clones, so each needs a grant that
permits that. Adjudicated **per file at primary source on 2026-08-15**, not by venue and not by
inference.

This said "every PDF under `references/`" until Round 50, which was false of a working checkout. Since 2026-12-01 every
PDF under `references/` is tracked (7), and the four the project keeps without redistributing them are kept locally,
outside the repository (the second table below). The distinction matters because it is exactly what the enforcing
test encodes -
`tests/test_bundled_reference_pdfs_carry_a_grant.py` derives its corpus from `git ls-files`, so a
sentence about "every PDF in the directory" describes a set the gate does not check and a clone does
not receive.

**Read arXiv licences from OAI-PMH, not from the Atom API.** `export.arxiv.org/api/query` carries no
licence field at all and reports "not present" even for a CC0 paper, so anyone adjudicating from it
reads the whole corpus as unlicensed. `oaipmh.arxiv.org/oai?verb=GetRecord&metadataPrefix=arXiv`
returns a real `<license>` element. **Two of the seven** papers kept below are licensed exactly
because that distinction was checked - the two whose "Verified at" column reads `arXiv OAI-PMH`.

This said "three of the six" until Round 49 and was wrong in both numbers: the table below has seven
rows, and only two of them are arXiv papers at all. Recounted against the table rather than adjusted
by arithmetic, because a count corrected without looking is a count that will drift again.

### Kept - an explicit grant permitting redistribution

| File (`references/`) | Identified as | Licence | Verified at |
|---|---|---|---|
| `Efficient_Simulation_of_Quantum_Secure_Multiparty_Computation.pdf` | arXiv:2501.10083v1 (2025), one author's reworking of Sutradhar and Om, Sci. Rep. 11, 2206 (2021) | **CC0 1.0** on the posting (arXiv), over an article under **CC BY 4.0** (Crossref, read 2026-11-08), which permits a reworking with credit; the credit is at `references/REFERENCES.md` and in the posting's own references | arXiv OAI-PMH `<license>` and Crossref `license` |
| `Quantum_Federated_Learning_A_Comprehensive_Survey.pdf` | arXiv:2508.15998v1 | **CC BY 4.0** | arXiv OAI-PMH `<license>` |
| `Quantum-Secure_Multiparty_Deep_Learning.pdf` | Phys. Rev. X **15**, 041056 (2025), DOI `10.1103/k8wg-qmbh` | **CC BY 4.0** | Crossref `license` (`vor`) and the PDF's own page-1 footer; the DOI is APS's new format, and the old-style `PhysRevX.15.041056` is not registered |
| `Quantum_Secure_Multiparty_Computation_based_on_Secure_Summation_and_QKD.pdf` | Research Square `10.21203/rs.3.rs-6706796/v1` | **CC BY 4.0** | Crossref `license` and the PDF's own cover page |
| `Rate-1_Quantum_Fully_Homomorphic_Encryption.pdf` | IACR ePrint **2020/1454** | **CC BY 4.0** | ePrint licence link; **byte-identical** to the live ePrint PDF, sha256 `75abdb4e...`, 357,090 B |
| `Leveraging_ASIC_AI_Chips_for_Homomorphic_Encryption.pdf` | IACR ePrint **2026/160** | **CC BY 4.0** | ePrint licence link; **byte-identical** to the live ePrint PDF, sha256 `65e6ccae...`, 3,634,311 B |
| `Quantum_Delegated_and_Federated_Learning_via_Quantum_Homomorphic_Encryption.pdf` | *Research Directions: Quantum Technologies* **3**, e3, `10.1017/qut.2025.2` | **CC BY 4.0** | Crossref `license` and the PDF's own page-1 statement |

The last row is a **swap, not a survival**. The arXiv preprint of that paper (arXiv:2409.19359) is
under arXiv's default licence and grants nothing, but the journal version of record is CC BY 4.0, so
the file was replaced rather than dropped and the reference is unchanged; the preprint's copy was
removed from the repository's history on 2026-10-31, with the four files below. Byte-identity for
the two ePrints is recorded because those two PDFs carry no self-identification at all - `Rate-1` has no
arXiv stamp, no DOI, no copyright line and no venue header anywhere in 34 pages, so matching the
live ePrint byte for byte is the only thing that ties the file to the licence being claimed for it.

### Excluded - not redistributed

**Kept locally, outside the repository** (since 2026-12-01; until then `.gitignore` named each file). Each licence was
read again on 2026-12-02, at the arXiv abstract page of each version and arXiv's OAI-PMH record:

| File | Licence | Why it is not tracked |
|---|---|---|
| `AML-QKD_Adaptive_Machine_Learning_..._in_QKD.pdf` (arXiv:2603.04192v2) and `OptiQKD_A_Machine_Learning-Optimized_..._Distribution.pdf` (its v1) | arXiv `nonexclusive-distrib/1.0`, on both versions | Grants **arXiv** the right to distribute and third parties nothing. Until 2026-12-02 this section called both CC BY 4.0, which neither is; they were excluded then for their size (about 17 MB each), and the licence alone excludes them now |
| `Information-Theoretic_Solutions_for_Seedless_QRNG_..._Combination.pdf` (arXiv:2603.26907) | **CC BY 4.0** | The licence would permit it; nothing here needs a copy in a clone, so `references/REFERENCES.md` cites it by URL |
| `The Business of Quantum Technologies.pdf` | a copyrighted book; no grant found | Background reading only; no claim here rests on it |

**Removed from tracking in Round 45**, excluded by `.gitignore` until 2026-12-01, and removed from the repository's
whole history on 2026-10-31. GitHub held copies in the repository's read-only pull-request refs, which
a force-push does not rewrite. On 2026-11-02 this repository was created again from a rewritten history
with no pull-request refs, and the repository that holds those refs is private
([`docs/deliverable-verification.md`](docs/deliverable-verification.md), Round 86). All four remain cited
in `references/REFERENCES.md` with their URL.

| File | Licence | Why excluded |
|---|---|---|
| `EncFormer_..._over_Encrypted_Data.pdf` | arXiv `nonexclusive-distrib/1.0` | Grants **arXiv** the right to distribute and grants third parties nothing |
| `Reverse_Delegated_Training_..._Homomorphic_Encryption.pdf` | arXiv `nonexclusive-distrib/1.0` | Same |
| `Experimental_secure_multiparty_computation_..._bit_commitment.pdf` | **CC BY-NC-ND 4.0** (npj Quantum Information, Crossref `vor` + `tdm`) | NonCommercial and NoDerivatives both conflict with this repository's Apache-2.0 posture. Section 7 above already rejects a *dataset* on this exact licence, so bundling this was the inconsistency |
| `Quantum-Safe_Multi-Party_Computation_..._Gopher_Security's_Quantum_Safety_Blog.pdf` | **none found** | A vendor blog page printed to PDF. No grant in the document or on the source page |

The last row is **not** recorded as "all rights reserved". That phrase appears nowhere in the source
and would be an inference; what is true is that no grant was found, and this project's own rule -
`scripts/train/genomics_prs.py`, *"SILENCE IS NOT PERMISSION"* - makes an absent grant sufficient
to exclude without needing to characterise it further.

### What this replaced

Until 2026-12-01 `.gitignore` excluded reference PDFs by name, on **size** (about 35 MB in all) and one copyright
call rather than on licence; a CC BY-NC-ND camera-ready shipped while larger files stayed out, and a 1.8 MB CC BY 4.0
paper was excluded under the size rule. Since then `.gitignore` names no PDF, the untracked ones are kept outside the
repository, and each has a row above stating its licence and its reason; the earlier text of this section, with its two
rounds of corrections to those rules, is in the repository's history.

Enforced by `tests/test_bundled_reference_pdfs_carry_a_grant.py`, which derives the corpus from
`git ls-files` rather than a glob - so a newly committed PDF is in scope the moment it is tracked,
and cannot be admitted by editing a list.

## Vendored schemas

`schemas/cyclonedx/` holds the CycloneDX 1.7 JSON schema (`bom-1.7.schema.json`, `spdx.schema.json`, `jsf-0.82.schema.json`, `cryptography-defs.schema.json`) from `CycloneDX/specification` at tag 1.7.2, unchanged (compiled by Ajv into the Validations page's schema check, so the page serves their licence in `/licenses/data-notices.txt`), under the Apache License 2.0 (the `LICENSE` file beside them). `tests/test_r86_cbom.py` validates this repository's CBOM against them, offline.
