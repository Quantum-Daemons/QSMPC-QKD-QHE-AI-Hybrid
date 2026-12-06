# Research sweep, August to November 2026 (read on 2026-11-21)

The owner's choice of 2026-11-21, after the live audit: search the work published from August to November 2026 for each
use case, and record anything that changes a figure, a comparison or a claim on the pages, with its source. Each item was
read at its origin (the arXiv API and abstract page, the IACR ePrint record, the publisher's or project's own page) on
2026-11-21. "Cited" means a page or a model card now names it; "read, not cited" says why not.

## Across the pages: the cost of Shor's algorithm

| Source | What it states | Use |
|---|---|---|
| Pappalardo, Goudarzi, Hertz, Jacinto et al., "Shor's algorithm compiled on cat qubits: 22 593 qubits for RSA-2048 in 3.14 days", arXiv:2610.37839 (v1 2026-10-27, v2 2026-11-19), IACR ePrint 2026/2665 (CC BY) | RSA-2048 with about 23,000 cat qubits in 3.14 days, at a 1 us cycle, a 10 us reaction time, phase-flip noise $`p_Z = 5 \times 10^{-4}`$ and no bit flips; about 45,000 with a bit-flip time of about an hour; secp256k1 with at most 30,000 cat qubits in an hour; RSA-2048 in 1.25 hours on about 611,000 | Cited on `/value` |
| Webster, Berent, Chandra, Hockings et al., "The Pinnacle Architecture", arXiv:2602.11457 (v2 2026-05-05) | RSA-2048 with fewer than 100,000 physical qubits on quantum LDPC codes, at a $`10^{-3}`$ error rate, a 1 us cycle and a 10 us reaction time | Cited on `/value`: a 2026 estimate the card had left out while it said "Two 2026 preprints" |
| Xue and Covey, arXiv:2605.03951 (2026-05-05) | RSA-2048 on a half-million-qubit modular atomic processor, in 16 percent more time than one module (v1; v2 of 2026-12-02 says about 10 percent) | Read, not cited: a distribution result, not a lower count |

`/value`'s card now lists the four 2026 estimates, each under its own hardware assumptions, and says they are not on one
scale.

## Telecom: attacks on a QKD link, classified

| Source | What it states | Use |
|---|---|---|
| Isha, Singh, Kumar, Pal, Hambarde and Shukla, arXiv:2608.04047 (2026-08-04) | Seven BB84 eavesdropping attacks and a normal channel, under noise and loss, from 63 temporal QBER features: XGBoost at 88.01 percent accuracy and macro F1 0.8803 over ten runs; a fixed 11 percent QBER threshold at 25.82 percent accuracy as an attack-or-normal detector | Cited in the telecom note: the nearest published task in shape, classical, on another simulator |
| Das, Ahmed, Hussain and Pham, "QF-LOG", arXiv:2610.25203 (QUANCOM 2026) | Macro F1 0.8211 to 0.8243 on its generator, 0.5645 to 0.5669 on the same equations under shifted operating parameters | Cited in the telecom note: an in-distribution synthetic score need not travel |
| Mohamed and Al-Kuwari, arXiv:2603.03502 (2026-03-03) | Intrusion detection in decoy-state QKD as a minimax game, keeping 82 to 92 percent of the honest finite-key rate under adaptive attacks | Read, not cited: a different objective (secret-bit retention) |

The telecom note's earlier "nearest strong 2026 result" was IACR ePrint 2026/1282, on entanglement-based BBM92 and binary
detection. It stays, as the result on a different problem.

## Finance: AML on AMLworld HI-Small

| Source | What it states | Use |
|---|---|---|
| Losavio, Fenoglio, Gjoreski and Langheinrich, "Pricing Cross-Bank Context in Federated Anti-Money Laundering", arXiv:2610.35996 (ICAIF 2026 workshop, non-archival) | On HI-Small, across six GNN backbones and up to 32 silos, the transactions both banks already record give the largest gain. In its controlled synthetic studies, one protected count per account stays useful "even under strong privacy protection", while the noise that protects shared GNN states erases their value; HI-Small's two counts are not tested under protection (re-read 2026-11-29) | Read, not cited on a page: federated detection, where the finance page's DP protects one published count |
| Shahbazi et al., arXiv:2609.37155 (2026-09-29) | A GATv2 variant on HI-Small at AUPRC 64.85 and "best F1" 68.42, on a chronological 70/15/15 split | Read, not cited: its best F1 is the maximum of a threshold sweep on the test split (its Eq. 32, read in the full text on 2026-11-29) |
| IACR ePrint 2026/2879 (2026-11-12, CC BY) | MPC across institutions for systemic portfolio analysis (1 to 4 minutes) and repair (2.6 to 8.8 hours; 13 to 21 minutes federated) on public portfolios | Read, not cited: cross-institution MPC in finance, not AML |

MEGA v3 (TMLR 08/2026, Multi-FraudGT at 75.81) was already in `docs/findings.md`.

## Medical and genomics: encrypted inference

| Source | What it states | Use |
|---|---|---|
| Biswas et al., "Safhire", arXiv:2509.01253 (v2 2026-10-16, accepted by TMLR) | Linear layers under FHE on a server, non-linearities in plaintext at the client, intermediate values shuffled so the client cannot rebuild the model; up to 7.6x and 7.4x lower latency than Orion and Concrete-ML | Cited on `/value`: the medical CNN student's split is published |
| Galanopoulos, Provatas and Georgakopoulos-Soares, arXiv:2609.16211 (2026-09-14) | A genomic foundation model under client-assisted approximate HE: all released blocks and the head for one input, in 6,683 s and 9,839 MiB on one accelerator | Cited on `/value` beside Safhire |
| Ucar and Tuncer, Zenodo record 23771403 (2026-10-29, CC BY-SA 4.0) | Code and data for segmentation under non-interactive CKKS with the Orion compiler, without bootstrapping: lung fields on chest radiographs and lesions on breast ultrasound | Read, not cited: segmentation on a server; no paper linked yet |
| Backour et al., "Encrypt What Matters", arXiv:2609.09357 | Selective homomorphic inference over a region of interest | Read, not cited |

A search for peer-reviewed encrypted neural-network inference in a browser tab, from August to November 2026, found none,
so `/value`'s "not found" stands.

## Satellite

| Source | What it states | Use |
|---|---|---|
| Nguyen, Rozenberg, Zhu and Hu, arXiv:2607.07335 (2026-07-08) | Supervised (multiscale CNN, GCN, GAT) against unsupervised (Elliptic Envelope, ECOD) detectors on ESA-ADB: supervised detect better, unsupervised cost less | Read, not cited: no figure in the abstract to set beside the page's |

ESA-ADB (arXiv:2406.17826v2), Lyu (arXiv:2607.11969v2) and the 2 km free-space QKD link (arXiv:2607.24118v2) are each still
at the version the pages cite.

## DeFi

| Source | What it states | Use |
|---|---|---|
| null402, its site (read 2026-11-21) | A confidential lending app on Zama's fhEVM on the Ethereum Sepolia testnet, with liquidation triggers through the Gateway's asynchronous decryption; "fhEVM Mainnet Ready" is a label, and no mainnet contract is shown | Recorded in `defi-lending-key-custody.md`: the page's "no confidential liquidation in production" stands |
| IACR ePrint 2026/1728 (2026-08-18, CC BY) | Aave V3, SparkLend, Compound III and Morpho Blue in matched Ethereum fork tests, liquidation outcomes included | Read, not cited: the page re-derives Aave V3 and compares no protocol |

## Standards

- FIPS 206 (FN-DSA) and FIPS 207 (HQC): no draft in NIST's FIPS listing, and none in the PQC project's news after IR 8547
  (2026-10-27). No page names either.
- ISO/IEC 28033 (fully homomorphic encryption): the ISO catalogue could not be read past its bot check on 2026-11-21.
  Read in a browser on 2026-11-22: Part 3, the CKKS part, and Part 4 are under publication (stage 60.00), Part 1's
  FDIS is registered for formal approval (50.00), Part 2 is at DIS (40.60) and Part 5 at WD (20.60). On 2026-12-03
  Parts 1 to 4 were at the same stages and Part 4's page gave a publication date of 2026-12. None is
  published, so the CBOM check stays on the HE Standard v1.1 (2018) until Part 3 is; `docs/threat-model.md` carries the
  stages. Since 2026-11-30 the check and the CBOM test also hold every set to Table 5.2 of Bossuat et al.'s 2025 security
  guidelines (IACR Communications in Cryptology 1(4); classical only), the Standard's post-quantum column staying the
  stricter test (`docs/findings.md`).

## Additions of 2026-11-27 (each read at its source that day)

A second pass over the window found three statements stale and eight works not cited before. The stale three are
corrected where they stand: marimo 0.26.0 reached PyPI on 2026-11-24 (`notebook-walkthroughs.md`; the walkthrough
moved to it on the owner's choice of 2026-11-27), SilentWood's v3 of 2026-09-27 is retitled and its 4.37 s and 1.97 s are
Table 2's means over 13 UCI datasets at 16-bit inputs, and the iDASH 2026 page names each track's winners since
2026-11-19 (both in `model-choice-vs-2026-practice.md`).

| Work | What it reports | Where it bears |
|---|---|---|
| Abraheem and Edhirig, Wadi Alshatti Univ. J. Pure Appl. Sci., 2026-08-07 | zero-shot XGBoost between 5G-NIDD and NetsLab-5GORAN-IDD near chance in at least one direction of each matched task (balanced accuracy 0.500 to 0.558); a classifier tells the corpora apart at 0.993 | cited beside the re-run's cross-testbed figures (`docs/models-and-benchmarks.md`, `model-choice-vs-2026-practice.md`) |
| Luo, IACR ePrint 2026/3021, 2026-11-24 | one-shot secure aggregation under a lattice assumption, clients joining or dropping, a malicious server with abort | named in `docs/threat-model.md` beside the secure aggregation's omissions; not adopted |
| Nguyen et al., arXiv:2611.09992, 2026-11-03 | a federated lightweight transformer for network-layer attack detection on O-RAN traffic | read, not cited: a federation on NetsLab's corpus, not an encrypted one |
| Shokri and Tsoutsos, BIFOLD, IACR ePrint 2026/3054, 2026-11-26 | memory-efficient homomorphic CNN inference over bivariate rings, smaller evaluation keys | read, not cited: bears on the key sizes that keep encrypted CNNs out of a tab |
| Cerasuolo et al., arXiv:2611.20812 (v2 2026-11-23) | a catalogue of 234 traffic datasets, 92 released in 2023 or later | read, not cited |
| Bespalova et al., arXiv:2611.00255 | QCNNs and their classical surrogates on long-range strongly correlated quantum data | read, not cited: quantum data, not this project's classical inputs |
| Mordarski et al., arXiv:2609.30581 | depth-one homomorphic federated learning of quantum neural networks | read, not cited |
| Resende, El Mrabet and Kuhne, arXiv:2611.12367 | an agile homomorphic-encryption and ML-KEM scheme for health data | read, not cited |

Withdrawn, so not cited: CipherGenome (arXiv:2609.35883), withdrawn by its authors on 2026-10-01 pending an
institutional intellectual-property review.


## Additions of 2026-11-29 (each read at its source that day)

A third pass over the window, for works not yet cited, found three statements to change and the works below. The
three are changed where they stand:

- Microsoft SEAL is at 4.7.3 (2026-11-28; a BGV-only fix, issue #768), in `docs/development.md` and
  `docs/threat-model.md`.
- The QKD finite key is called a finite key by its named formula, not a composable one. Tupkary, Tan, Nahar, Kamin
  and Luetkenhaus, *Rev. Mod. Phys.* **98**, 035003 (2026-09-08), find gaps in Lim et al. 2014 and Rusca et al. 2018 as
  published (`docs/models-and-benchmarks.md`, The QKD key blocks).
- The finance ceiling's best published figure (TCEE, below) waits for the owner's choice, since its split and model
  class differ from those of the table the ceiling now cites.

| Work | What it reports | Where it bears |
|---|---|---|
| Savvidi, Bilgi, Atasu and van Deursen, TCEE, arXiv:2610.29667v1 (2026-10-21), ACM ICAIF '26 | frozen Chronos-2 embeddings of each account's history on the edges; on HI-Small minority-class F1 $`77.88 \pm 1.34`$ and PR-AUC $`79.94 \pm 0.79`$ over five seeds (Table 2), on a 64/19/17 split (Table 1), where its Multi-GNN row scores 49.28 | the finance ceiling (0.7581, MEGA's Table 16) is no longer the best published HI-Small figure; a different split and setup |
| Heijmans, Bilgi, Wang and Atasu, arXiv:2610.31718v1 (2026-10-22), LoG 2026 | learned edge-rewiring attacks cut Multi-GNN's PR-AUC on Small HI and LI by up to about a fifth; adversarial training helps | an evasion threat this project's compact GNN (distilled from Multi-PNA+EU) is not evaluated against |
| Google, HEIR demos (blog of 2026-08-14; code exported 2026-08-11, Apache-2.0) | a three-layer MLP fraud detector and a KitNET network-anomaly detector compiled to CKKS, on Lattigo and OpenFHE, server-side | an industry toolchain now ships an encrypted MLP fraud detector and an encrypted Kitsune, still not a production service |
| Das, Azad and Saxena, IACR ePrint 2026/2464 | of 1,891 candidate pairs among 62 private-transformer systems, one is directly comparable under shared assumptions | supports the pages' "not on one scale, not ranked" |
| Perez et al., SecAgg++, IACR ePrint 2026/2497, AISec 2026; Azimi, Pilaram and Mohajeri, PQ-DVSA, IACR ePrint 2026/2394 | post-quantum masked aggregation with dropout recovery; PQ-DVSA also verifies the server's result | the two residuals `docs/threat-model.md` names for the masks (X25519 seeds alone; no dropout recovery) now have citable routes; cited there on 2026-11-30 |
| Dona, Brunner, Troyano Olivas, Fung, Peev and Iacca, arXiv:2610.06420v1 (2026-10-05) | pairwise masks keyed by a continuous-variable QKD testbed (about 5 kbit/s) for federated learning on NIH ChestX-ray14 | the nearest real-QKD demonstration of this project's QKD-keyed aggregation, whose QKD leg is simulated |
| Morona-Minguez, Perez-Gonzalez and Pedrouzo-Ulloa, arXiv:2609.01945v1; Kook, Kang and Lee, ePrint 2026/2897; Li, Hong and Wei, ePrint 2026/2675 | multi-secret-key averaging that cancels the noise at decryption; dealer-free threshold-CKKS aggregation for fixed cohorts; noise cleaning for asynchronous threshold CKKS in OpenFHE | alternatives to the exponential flooding of `threshold-noise-flooding.md` |
| Liu, Rosulek and Trieu, ePrint 2026/1985, ACM CCS 2026; Li, Wang and Zhang, Beasley, ePrint 2026/2010; Shin et al., Shifting Dark Matter, ePrint 2026/2928 | small-set PSI from ML-KEM and Keccak; a lattice-based verifiable OPRF prototype; a two-query key recovery on a post-quantum OPRF of IEEE S&P 2026, at about $`2^{67}`$ work against a claimed 128 bits | the post-quantum OPRF residual of the PSI now names two candidates and rules out a third; cited in `docs/threat-model.md` on 2026-11-30 |
| Fu and Wang, arXiv:2608.27766v1 (2026-08-27) | sampling noise and then scaling it confines it to a sparse set; attacks on two multi-party DP systems succeed almost always | a reason for the page's exact discrete-Gaussian sampler, which scales the counts, not the noise |
| Haener et al., arXiv:2609.05625v1 (2026-09-04) | a 256-bit elliptic-curve discrete logarithm in about 26 days on about 19,400 physical trapped-ion qubits | missing from the value page's 2026 resource estimates; added to its card on 2026-11-30 (25.7 days, 19,397 qubits, an estimated 63% success, read at the arXiv record) |
| Saad, Toufah and El Hafidi, arXiv:2611.32942v1 (2026-11-24) | on WDBC with selection inside the training data an 8-qubit fidelity kernel trails the selected classical model; best-of-30 seeds adds 0.021 on BreastMNIST | supports `qcnn-vs-published-wdbc.md` and the pages' disclosures of seed selection |
| CISA, ASD's ACSC and NSA, "Post-Quantum Questions to Ask Your Vendors" (2026-11-05; ACSC's first edition 2026-07-16) | asks a vendor for a CBOM or equivalent inventory and for evidence of validation or independent scrutiny of its cryptographic libraries | an outside reference for the CBOM page; the ACVP and Wycheproof checks are evidence of the second kind for ML-DSA and ML-KEM, and nothing comparable exists for node-seal's CKKS |
| Deng et al., FVQKD, arXiv:2610.30645v2 (2026-10-27) | a machine-checked proof of composable finite-key BB84 in the Tomamichel et al. 2012 setting | the finite-key residual of `docs/findings.md` |
| Zhong et al., arXiv:2610.16128v1 (2026-10-12) | a breast-ultrasound model trained on 9,941 patients from 20 datasets, generalising across 14 test sets | a contrast for the BUS-BRA and BrEaST cards, at a scale this project does not train |

Checked and unchanged on 2026-11-29: node-seal 7.0.0, OpenFHE 1.6.1, Lattigo v6.2.0, @noble/post-quantum 0.7.1,
@noble/curves 2.4.0, Pyodide 314.0.8, marimo 0.26.0, liboqs 0.16.0, CycloneDX 1.7.2 and scikit-learn 1.9.1 are the
latest; no FIPS 206 draft is listed. Outside the window but relevant: Bossuat et al., "Security Guidelines for
Implementing Homomorphic Encryption", IACR CiC 1(4), 2025 (published 2025-01-13; ePrint 2024/463), carries more recent security tables than the Standard
v1.1 the parameter check holds the sets to; checking the sets against it is a follow-up.

## Re-read on 2026-11-30 (a fourth pass over 24 works of the window)

Of the 54 arXiv works dated 2026-08 to 2026-11 that the repository cites, 24 are not named in the tracked check
records (the verification log, the deliverable register and these sweep records), although the second pass of
2026-11-29 read all 24 among its 45 (commit ad63133). Each was read again at arXiv on 2026-11-30 (the abstract, and the
HTML or PDF where a figure needed it). All 24 exist, none is withdrawn, and none is attributed to the wrong authors.
Nine sentences that the earlier pass had left still said more than, or other than, the paper does, and are corrected
where they stand:

| Work | What the repository said | What the paper says | Where corrected |
|---|---|---|---|
| FlowShield, arXiv:2608.17355 | BybitML "CC BY-NC 4.0 on a private OSF project" (from the survey) | "publicly available" at an OSF link, open-sourced; no licence named | `references/aml-real-data-2026-11.md` |
| Bian et al., arXiv:2610.21127, accepted to IEEE S&P 2027 | a reaction attack "recovers a CKKS secret key" | a ternary secret key, where public coefficient-to-slot evaluation keys meet a client's 1-bit validity response | `references/telecom-real-data-2026-11.md` |
| Abbasi, arXiv:2609.31141 | a distilled student "no better calibrated" than a temperature-scaled direct one | distillation gave no gain in detecting unknown traffic over that student or over label smoothing | `references/telecom-real-data-2026-11.md`; the frozen pre-registration by `references/telecom-nidd-ckks-student-preregistration-addendum-citation.md` |
| Mazzanti et al., arXiv:2608.11155 | "neither tested SEAL or node-seal" | the authors' C-CKKS is "implemented based on OpenFHE, HEaaN, SEAL and PyFHE"; node-seal is not tested | `docs/threat-model.md` |
| Malik, Anwar and Raza, arXiv:2608.07626 | three vulnerabilities with verified countermeasures | the same, in symbolic Tamarin models under the adversary Eve+, not as a claim about deployed systems | `docs/threat-model.md` |
| Chongder, Q-TRACE, arXiv:2611.28945 | the reference "must be taken under matching operating conditions" | a reference from other conditions raised alarms in every monitor tested; a matched one detected the probe (one hardware platform) | `references/telecom-real-data-2026-11.md` |
| Zhu, Jin, Aung and Xiao, FESC, arXiv:2608.17442v2 | "the same CKKS-to-MPC boundary as EncFormer and BLB, a mask uniform over the plaintext ring" | it instantiates EncFormer's complex-lane conversion and follows BLB and SiRNN for masking; the mask's distribution is in an appendix not read | `references/REFERENCES.md` |
| Maczan, arXiv:2608.08730v2 | the Fourth UK AI Conference 2026 (PMLR) as its venue | accepted to that conference, to be published in PMLR | `references/REFERENCES.md` |
| Rao et al., SPOQC, arXiv:2611.07861 | "ground tests only" | laboratory and hardware-in-the-loop tests; in-orbit validation is future work | `references/satellite-real-data-2026-11.md` |

Two descriptions are sharpened without a change of meaning: Guerrero et al., arXiv:2608.04112 (a poled-fibre phase
modulator; a finite secret-key rate per pulse in a four-dimensional QKD session) and Gandara Gandara et al.,
arXiv:2610.27856, whose three reasons for not adopting it are now marked as this project's own reading (the paper's
text neither states nor answers them).

Confirmed as cited: Loizou and Ghadafi, arXiv:2608.02147; Chan et al., arXiv:2608.11147; Poudel et al.,
arXiv:2609.02101 (mean AUC 0.802 federated, 0.812 pooled, 0.097 lost to naive averaging); Tory et al., arXiv:2609.03420
(read in the PDF: F1 from 0.9537 at $`\epsilon = \infty`$ to 0.7379 at $`\epsilon = 1`$, Worms 20 percent, Shellcode
52.5 percent, so the figures are no longer marked agent-read); Alcarria et al., arXiv:2609.10017 (monthly windows);
Kim and Lee, arXiv:2609.12911 (5,712 queries); Jang et al., arXiv:2610.14501; Elkhatib et al., arXiv:2610.19325;
Nguyen et al., PRICE, arXiv:2610.25286; Wodzinski and Szczerbiak, arXiv:2611.02856; Hoger and Owezarski,
arXiv:2611.06225; Chakraborty et al., arXiv:2611.12219; Foletto et al., arXiv:2611.12279, with its Zenodo record 24080253
(public, 2026-11-09, CC BY 4.0 and MIT, 896.7 MB).

The 2026 DOIs: of 74 distinct DOIs in the documents, 20 are dated 2026; all carry a note of where they were read except
three, checked that day and as cited: Bermejo et al., PRX Quantum 7, 020304 (published 2026-04-06); Chiu and Danisman,
Bank of Canada Staff Analytical Paper 2026-13 (April 2026); Ivchenko et al., Entropy 28(11), 1194, through arXiv:2608.09793's
journal reference, the publisher's page refusing automated access.

## Additions of 2026-12-01 (a fifth pass: what changed since 2026-11-26, each read at its source that day)

Software and standards, read at each project's releases or advisories (GitHub API) on 2026-12-01:

- **liboqs GHSA-454p-339c-wp9p** (published 2026-11-25, high): CROSS signature verification reads the signature
  before checking its length. The advisory names versions up to 0.15.0 and main as of 2026-03-30; its fix
  (liboqs#2555, 2026-09-09) is 34 commits after the 0.16.0 tag, 0.16.0 turns CROSS on by default, and the API image
  builds 0.16.0 with the defaults, so the verifier is compiled in. It is fixed only in 0.17.0, not released (the latest
  release is 0.16.0, 2026-07-09). The 2026-11-29 pass had missed it. No path here reaches it; the MCP channel, which
  took the scheme from its message, now verifies with the sender's own algorithm
  (`tests/test_r86_mcp_signature_alg_is_the_senders.py`; `docs/deliverable-verification.md`).
- CycloneDX: the latest specification release is still 1.7.2 (2026-09-17); there is no 2.0 tag.
- cdxgen: the latest release is still 13.9.0 (2026-11-27); issues #4917 and #4918 (JavaScript CBOM primitives and key
  entries) were closed on 2026-11-29 on the main branch, in no release yet, so the report-only cdxgen job's view of
  `web/` will change at the next release.
- Microsoft SEAL v4.7.3 (2026-11-28), as `docs/threat-model.md` already records; sbomqs v2.1.4 (2026-11-27), while CI
  pins 2.1.3, which stays until the owner moves it (moved to 2.1.4 the same day, on the owner's choice).

Works read at arXiv (API records) or IACR ePrint (abstract pages) on 2026-12-01, submitted 2026-11-15 to 2026-11-27:

| Work | What it reports | Bearing here |
|---|---|---|
| Gao, Shenghan et al., arXiv:2611.37085 | distilling pathology foundation models into ResNet-18 and ConvNeXt-T on MIDOG++'s breast subset, one scanner held out: distillation transfers the teacher's AUROC but not its F1 robustness; for ResNet-18 and three of four teachers the operating point and BatchNorm statistics account for 51 to 75 percent of the teacher's advantage; one logit offset fitted to the teacher's predictions on unlabelled images recovers the operating point | the medical client encoder is a distilled student; its BreastMNIST ranking did not carry to an unseen site (`docs/measurements/medical-r1b-external-sites-2026-11-30.json`), a different setting (ranking lost, not only the threshold) |
| Fan and Li, arXiv:2611.33843 | unsupervised domain adaptation for breast-ultrasound segmentation on BUSI, BUS-BRA, BrEaST, BUS-UCLM and OASBUD, eleven source-target directions; with BrEaST as the source none of the methods surpasses source-only training on BUS-UCLM; the authors call the study exploratory | the same public sites as the medical cross-site checks; segmentation, not classification |
| Park, Jungmin et al., arXiv:2611.25339 | an ML-KEM-768/ML-DSA-65 accelerator passes all 85 interface-applicable NIST ACVP cases and 484 ML-DSA known answers, yet its simulation gates kill only 76 percent of 399 netlist mutants | passing official vectors is evidence of conformance on those cases, not of a correct implementation, as the Validations page states |
| Chang, Ke et al., DuetFHE, arXiv:2611.29350v2 | a compiler that squares both lanes of a complex-packed CKKS slot with one ciphertext multiplication | the square-activation heads use real packing and one square; noted, not adopted |
| Pentyala, Sikha et al., arXiv:2611.25664 | two-server secret-shared inference for drug-target interaction on GPUs, the iDASH 2026 Track III method | the published MPC-inference practice the page's split designs are compared with |
| Ciuonzo, Domenico et al., arXiv:2611.32314 | a hybrid QML intrusion detector against deep learning on IoT traffic: deep learning generally ahead | consistent with the pages not claiming a QCNN advantage |
| Wang, Ruize et al., ePrint 2026/3027 | a chosen-ciphertext side-channel attack on the Adams Bridge ML-KEM/ML-DSA accelerator of Caliptra 2.1 | hardware side channels are outside this project's scope (`docs/threat-model.md`); noted |
| Salom, Magali et al., ePrint 2026/2914 | recovery of an HQC secret key from its distance spectrum by side channel | HQC appears only as a roadmap entry; noted |
| Lee, Jonghoo et al., ePrint 2026/3066 | homomorphic matrix multiplication in every encoding | relevant to encrypted dense layers; noted, not adopted |

Nothing here changes a figure on the pages.

## Additions of 2026-12-01 (a sixth pass, the evening)

Read at each source on 2026-12-01, after the fifth pass of the same day: GitHub's API, npm, PyPI, the Go proxy, OSV, the
arXiv API and abstract pages, IACR ePrint's abstract pages and the IETF Datatracker. Nothing tracked here was found wrong;
one date was made precise (`docs/threat-model.md`, react-router).

- **Software.** No release since the fifth pass of anything the page or the gate pins: liboqs 0.16.0 (no 0.17.0 tag;
  its RC1 notes, liboqs#2742, still open), liboqs-python 0.16.0.2, @noble/post-quantum 0.7.1, @noble/curves 2.4.0,
  node-seal 7.0.0, SEAL 4.7.3, Lattigo v6.2.0, OpenFHE 1.6.1, CycloneDX 1.7.2, cdxgen 13.9.0, sbomqs 2.1.4, OSV-Scanner
  2.7.1, Polytune v0.2.0-alpha.4, MPyC 0.11 and marimo 0.26.0; Pyodide's newest is 314.0.8, and the walkthrough
  pins v314.0.0 (`scripts/build_walkthrough.py`). OSV's batch query finds no advisory
  against a pinned version. On cdxgen's main branch, cdxgen/cdxgen#4926 (merged 2026-11-30, unreleased) changes how the
  JavaScript CBOM reads Node.js RSA calls and WebCrypto arguments, so the report-only `cdxgen` job's view of `web/`
  changes at its next release.
- **react-router.** GHSA-2rq8-3rm6-2w8f and GHSA-qhgm-jj2j-75wj were disclosed by the maintainers on 2026-11-18 and
  entered the GitHub Advisory Database, which the offline databases follow, on 2026-12-01; the page moved to 7.18.7 that
  day. GHSA-mjj8-rxh9-q8f5 (medium, entered the same day) is fixed in 7.18.4, which the page already ran.
- **Standards.** draft-ietf-tls-mlkem went back to Stream Hold on 2026-11-30 (its Datatracker history); nothing here
  cites it. FIPS 206 is still unpublished; ETSI GS QKD 014 and 015 publish the same editions as on the fifth pass.
- **Works read at arXiv or ePrint (2026-11-25 to 11-29).** None changes a figure on the pages.
  - ePrint 2026/3037, Shokri and Tsoutsos, *LUTune*: rewriting TFHE activation lookup tables runs VGG6 5.2 times faster
    with evaluation keys 17.2 times smaller than Concrete ML's fastest configuration. TFHE, not the CKKS squares here.
  - ePrint 2026/3042, Hwang and Seo, *End-to-End Framework for Maliciously Secure Threshold Homomorphic Encryption*:
    security against malicious parties from key generation to decryption, about 5 s of proving per phase at ring degree
    $`2^{13}`$ and a 200-bit modulus, the size of the threshold tier's `bgv-128` aggregation setting
    (`wasm/qsh-fedthresh/agg/agg.go`). It qualifies, without contradicting, the threat model's statement that none of
    the federated-aggregation designs here authenticates a party.
  - arXiv:2611.35116, Shin, Sweke and Eisert: trained variational models often admit learnable tensor-network classical
    representations; arXiv:2611.37121, Asinari and Piredda: gradient-boosted trees stay competitive with their quantum
    models; arXiv:2611.38592, Bhatia and Choudhary: a classical residual with the same routing matches the quantum one.
    All three agree with the comparators' standing here (`docs/use-cases.md`). arXiv:2611.37006, Tomono and Tsujimura,
    reports quantum kernels ahead of an RBF kernel and an isolation forest on one acoustic task; nothing here claims an
    advantage, so it does not conflict.
  - arXiv:2611.39684 (*PRCA-Net*, breast ultrasound on BUSI, BUS-BRA and UDIAT) makes no cross-site claim, so it does not
    bear on the external checks.
  - arXiv:2611.36399, Campos: leakage-resistant splits and cross-dataset tests deflate published intrusion-detection
    scores, as the 5G-NIDD re-run found here (`docs/models-and-benchmarks.md`).
  - arXiv:2611.39984, Alotaibi, Fetais and Al-Kuwari: a hybrid that falls back to post-quantum keys when QKD fails adds
    nothing over the post-quantum part alone, and a QKD block at $`\varepsilon = 10^{-10}`$ is worth about 33 bits;
    consistent with the threat model's reading of the simulated QKD link.
  - ePrint 2026/3104, Stehle: ML-KEM's failure probabilities proved to within one bit of the values FIPS 203 states.
  - ePrint 2026/3052, *One-Bit-per-Gate Distributed Garbling and Constant-Round Malicious MPC*: theory only; it bears on
    Polytune's per-gate cost.

### Additions of 2026-12-02 (a seventh pass)

Read at each source on 2026-12-02, 08:46 to 09:43 JST, after the sixth pass of the evening before: GitHub's API and the
projects' own security-advisory pages, npm, PyPI, OSV's API, arXiv's OAI-PMH interface and abstract pages (its export
API answered 403), IACR ePrint's abstract pages and the IETF Datatracker. The facts the batch acted on were read again
by hand the same morning (liboqs's and OpenSSL's releases, the TLS draft's history, the withdrawn paper's page, ePrint
2026/1591 and 2026/1693).

- **Advisories acted on.**
  - minimatch 11.0.4, locked by `docker/mcp-fs` (the full deployment's filesystem MCP server): GHSA-cf2h-pxjq-68xw
    (high), GHSA-hqmv-qgp3-jx75 and GHSA-c859-jr93-m5j4 entered GitHub's reviewed database on 2026-12-01, so npm audit
    and OSV-Scanner fail on that lock. Moved to 11.0.10, with the server itself from 2.2.0 to 2.4.1, which also fixes
    two advisories only its repository lists (GHSA-p9cv-8g75-4xcg and GHSA-rq2p-q7c4-6g27, a symlink swap after a path
    is validated).
  - Four more listed in their projects' repositories and not yet reviewed, so no scanner reports them today: fastapi
    (GHSA-f56c-v883-vx8r, moved to 0.165.0; no route here met its conditions), uv in the walkthrough's lock
    (GHSA-vjvj-3m3f-fgmm, moved to 0.13.12), DOMPurify among the development tools (GHSA-hrxw-jjj6-2g2j, moved to 3.5.0),
    and anyio 4.16.0 (GHSA-g36m-r6gw-cj73), which has no fixed release and is accepted in `osv-scanner.toml` with its
    reason (`docs/threat-model.md`).
- **Releases, no action.** liboqs 0.17.0-rc1 (2026-12-01, a pre-release) fixes both liboqs advisories the threat model
  lists, so their "fixed only in the unreleased 0.17.0" holds until the final release. OpenSSL 3.5.10, 4.0.4 and 4.1.1
  (2026-12-01) fix 13 and 16 CVEs, the most severe Moderate; the `cryptography` functions this project imports (HKDF,
  hashes, AES-GCM, X25519) are not among them. CycloneDX 2.0 is not released (the latest tag is 1.7.2; ECMA-424 is
  still its second edition, and Ecma's General Assembly meets on 2026-12-08 and 09). web-llm 0.2.88 and 0.2.89 are bug
  fixes; the pin stays 0.2.87. Everything else the sixth pass listed is unchanged.
- **Taken on 2026-12-03.** cryptography 51.0.0, on PyPI from 2026-12-02 00:09 UTC (after this pass), builds its Linux,
  macOS and Windows wheels with OpenSSL 4.1.1, where 50.0.2's carry 4.0.3. No advisory requires it, and none of 4.1.1's
  fixes is in the functions imported here (above), but the wheels the image and CI install now carry them: moved on the
  owner's choice of 2026-12-02, with the floor at 51.0.0 in `requirements-core.txt` and `pyproject.toml` and the lock
  regenerated (only cryptography moved; its 62 hashes are PyPI's). Its other changes (stricter X.509 parsing, DSA
  deprecated, the `*_into` methods refusing overlapping buffers, among others) touch no call here: the combiner, MCP and
  QRNG vectors regenerate byte for byte, and the tests that import it pass.
- **Standards.** draft-ietf-tls-mlkem left its Stream Hold on 2026-12-01 (the Datatracker's history), a day after
  re-entering it; nothing here cites the draft. RFC 10024 and RFC 10073 are as `docs/crypto-agility.md` names them;
  draft-ietf-ipsecme-ikev2-mlkem-09 is still awaiting its first editor. NIST lists no FIPS 206 or 207. ETSI publishes
  GS QKD 014 V1.1.1, 015 V1.1.1 and V2.1.1, and 020 V1.1.1; GS QKD 010 has no published edition.
- **Works of 2026-11-25 to 12-01** (every arXiv record in the window in cs, quant-ph, eess, q-bio, q-fin and stat, and
  186 ePrint records posted or revised). None changes a figure on the pages.
  - Model extraction from labels alone, for ReLU CNNs and Transformers of known architecture (ePrint 2026/902, revised
    11-26; 2026/3082, 3107, 3110): the threat model already disclaims protection against queries, and the weights are
    published.
  - FIPS 204-compatible threshold ML-DSA (ePrint 2026/3023, 3044, 3084), faster lattice-based PCFs for oblivious
    transfer (2026/3065), and an audit naming non-exact lattice signatures (2026/3113; standard ML-DSA is not among
    them): none touches a claim here.
  - DataSeal's checksum-based verifiable HE forged (ePrint 2026/3047, 3092): nothing here claims verifiable FHE.
  - HElix (ePrint 2026/3114), private genome similarity search: a different task from the polygenic score.
  - arXiv:2611.38056 argues the GS QKD 014 interface is not quantum-safe on its own; arXiv:2611.41427 reports QKD over
    deployed campus fibre with a one-time PQC KEM authenticating the first round; arXiv:2611.33942 and 2611.37051 find
    no quantum advantage over classical controls. All agree with the documents as they stand.
- **Cited works that changed.**
  - arXiv:2604.23490 (Liu et al.) is withdrawn: its v3 of 2026-10-13 is a 1 KB withdrawal by its first author. The
    note of 2026-10-23 had called it not withdrawn; `references/REFERENCES.md` and the register now say it is.
  - ePrint 2026/1591 has seven revisions, the last on 2026-11-03, and ePrint 2026/1693 (Gupte, Ragavan and Zhandry,
    with Lean 4 code) argues its algorithm does not solve the problem; the watch entry records both.
  - arXiv:2605.17061's v2 (2026-10-06) has nine dimensions where v1 had eight (`references/security-scoring-fact-check.md`).
  - TiRex-2 (arXiv:2607.01204) v2 is a NeurIPS 2026 oral, and ePrint 2026/2655 (OblivDGL) is at NDSS 2027 with a minor
    revision; neither changes how they are used here.

### Additions of 2026-12-03 (an eighth pass)

Read on 2026-12-03, from 01:00 JST, after the seventh pass: GitHub's API and advisory database, PyPI, OSV-Scanner's offline
databases, arXiv's OAI-PMH interface (listings of 2026-12-01 and 12-02) and abstract pages, IACR ePrint's recent pages, the
programmes of ACM CCS 2026 and NeurIPS 2026, the IETF Datatracker, ETSI's and ITU-T's publication pages, IANA's registries,
Crossref and Europe PMC. The facts the batch acted on were read again by hand the same morning.

- **An advisory in a lockfile no scan read.** The walkthrough's Pyodide lock (`walkthroughs/pyodide-lock.json`, the
  packages it runs in the visitor's browser, trimmed from marimo's own lock for marimo 0.26.0 and Pyodide v314.0.0) was not
  in `scripts/scan_lockfiles.sh`, and it locked pymdown-extensions 10.21.3: GHSA-9xwg-3r6f-jcx2 (medium, a path traversal in
  the b64 extension, fixed in 11.0.0, published 2026-07-24) and GHSA-gm37-52c6-37mw (high, a ReDoS in caret, tilde,
  betterem and magiclink, fixed in 11.0.1, published 2026-08-07). It moves to 11.0.2, inside marimo-base 0.26.0's own range
  (`>=10.21.2,<12`), through an override `scripts/build_walkthrough.py` applies and checks; the built walkthrough renders its
  Markdown with it. The scan now reads the file, written out as a Pipfile.lock so that it is read as locked (as a requirements
  list it is resolved, and marimo's lock pairs marimo-base 0.26.0 with msgspec 0.20.0, below what PyPI's marimo asks for, so
  the resolution failed and nothing was scanned); with 10.21.3 it reports the two advisories, with 11.0.2 none. Neither
  advisory was reachable outside the visitor's own tab.
- **Releases and advisories, no other action.** GitHub's reviewed database holds 80 advisories published or updated since
  2026-12-01 in npm, pip, crates.io and Go; the three that name a locked package (react-router, minimatch, vite) do not
  reach the locked versions. liboqs 0.17.0 is still a release candidate; cryptography 51.0.0 (taken above) has no successor.
- **Standards.** NIST lists no new post-quantum publication since 2026-11-25, and no RFC appeared in LAMPS, TLS, IPSECME,
  CFRG, PQUIP, MLS or PLANTS. ITU-T posted Y.3840 (11/26), *QKD networks - Quantitative objectives for delay-related QoS
  parameters*, to be published (`references/REFERENCES.md` now runs the series to it; still no QSDC recommendation). ETSI
  TS 104 146 V1.1.1 (2026-08), *Authenticated Quantum Safe Hybrid Key Establishment*, specifies establishing shared key
  material from several sources, traditional, post-quantum, symmetric and quantum ones, under a post-quantum authentication
  mechanism; only its scope was read, so nothing here claims to follow it. IANA's DNSSEC algorithm registry assigned 18,
  ML-DSA-44 (`MLDSA44`), on 2026-08-10 (draft-westerbaan-dnssec-mldsa-03).
- **Cited works that changed.** CROSS's code moved from `EfficientHE/CROSS` (now 404) to `EfficientPPML/CROSS` (MIT,
  v3.0.0 of 2026-09-18); `docs/findings.md` and `references/REFERENCES.md` follow it. Nikitin and Gursoy's polygenic-score
  reconstruction appeared in *Genome Research* on 2026-08-17 (DOI 10.1101/gr.282202.126); its abstract reports recovery on
  panels of up to 50 variants and does not repeat the preprint's 447-of-4,723 and 27-locus figures, which
  `docs/threat-model.md` now attributes to the preprint.
- **Data licences.** `DATA_LICENSES.md` corrects two excluded datasets (NSL-KDD's licence allows redistribution with a
  citation; Bank Account Fraud's authors list CC BY-NC-SA 4.0, still non-commercial), names the aave-address-book's new home
  (`aave-dao`, the same MIT and commit), and gives PGS000001's paper licence (CC BY on Europe PMC). Every other dataset's
  source agrees with the file; TCIA's pages, the BUSI authors' page and IEEE-CIS's rules could not be read
  from here (each already recorded); NIH's Box folder, read in a browser on 2026-12-03, says what the records say (FAQ Q04,
  and the change log's pixel-identical pairs of 2026-10-09, which `references/chest-xray-fl-prior-work.md` already handles).
- **Works of 2026-12-01 and 12-02** (arXiv's listings in cs, quant-ph, q-bio, q-fin, eess and stat, 26 ePrint records, and
  the CCS 2026 and NeurIPS 2026 programmes). None changes a figure on the pages, and no new work combines a QCNN with HE or
  MPC, keeps polygenic scores private, or encrypts GNN inference. Read at their abstracts: *Prior Shift in Disguise*
  (arXiv:2612.00810, 12-01) finds 13 to 44% of test flows copying training flows in CSE-CIC-IDS2018, NF-UNSW-NB15-v3 and
  CIC-IDS2017 unless duplicates are removed; whether any 5G-NIDD test flow repeats a training input is a cheap check not yet
  run here (a candidate, pre-registered first); *BlockGuard* (arXiv:2612.00377, 11-30) shows partial encryption of model
  updates leaving them reconstructible, in line with the masked aggregation's masking every coordinate; *PAPER*
  (arXiv:2509.22857, v3 of 2026-09-09, CCS 2026) trains low-degree polynomial activations close to ReLU, a candidate method
  for the finance square network (a pre-registration first); and *CipherFlow* (arXiv:2611.01450, NeurIPS 2026) places HE and
  MPC jointly by compiler, against the fixed split this project uses (linear layers under FHE, non-linear under MPC).

### Additions of 2026-12-03 (a ninth pass)

Read on 2026-12-03, from 21:30 JST, after the eighth pass: GitHub's advisory database (its REST and GraphQL interfaces),
RustSec, crates.io, PyPI, npm and the upstream release pages; arXiv's listing of 3 December and its API; IACR ePrint's
recent pages and OAI-PMH feed; the IETF Datatracker and its API, the RFC Editor and IANA's IKEv2 registry; ITU-T's AAP
list, ISO's catalogue, NIST's CSRC, CISA, NSA, NCSC, BSI, ETSI, ENISA, the European Commission, ANSSI, CRYPTREC and
C2PA's specification repository. The facts the batch acted on were read again by hand the same evening.

- **Polytune's fix, taken.** The dependency watch failed for `src/mpc/protocol.rs`: upstream's d1cd5a65 fixes
  GHSA-49vp-5r6p-c323, still unpublished that evening, in the output phase (`docs/threat-model.md` says what it was and
  why no run here depended on it). The pin moves to 0ceb86e7, the commit of the tag v0.2.0-alpha.5, which crates.io
  published at 12:40 UTC.
- **Advisories and releases, no other action.** GitHub's reviewed database holds 37 advisories published or updated
  since 2026-12-02 16:00 UTC (npm 14, pip 15, Go 8, crates.io none), and none names a package any lockfile here holds;
  RustSec's one addition (RUSTSEC-2026-0628, calamine) is not locked either. c2pa 0.92.4, a pre-release of 2026-12-02,
  moves ed25519-dalek to 3.0 for RUSTSEC-2026-0620; no c2patool release carries it yet, and CI's c2patool 0.29.0 reads
  only this repository's own test files. Pyodide 315.0.0a3 and JupyterLite 0.9.0b3 (2026-12-02 and 12-01) are
  pre-releases, and marimo 0.26.0, jupyterlite-core 0.8.7 and pyvista-wasm 0.17.0 are still the latest stable releases
  `references/notebook-walkthroughs.md` reads (the walkthrough stays on Pyodide 314); onnxruntime-web's latest is still
  1.31.1, and its repository page still answers 404, as `DATA_LICENSES.md` has recorded since 2026-11-22.
- **Statements without dates.** ONCD, NSA and CISA's joint statement on recent advances in cryptographic and
  cybersecurity capabilities (2026-12-02), NSA's press release of the same day with the advisory the clock already
  carries, NCSC's blog post on cryptographic agility in a PQC migration (2026-12-03) and BSI's press release urging a
  swift move to quantum-safe cryptography (2026-12-03) set no new date and bind no one, so the clock gains no row; none
  says RSA or elliptic-curve cryptography is broken.
- **Standards.** draft-ietf-ipsecme-ikev2-mlkem-09's RFC Editor state moved to In Progress on 2026-12-02 (18:04 UTC); it
  is still revision 09 in the IESG's RFC Ed Queue with no number, and IANA's method 36 still cites it, so the IKEv2
  card's dated line is checked again to 2026-12-03 (`references/net-key-schedules.md`). The IETF Last Calls of the MLS
  post-quantum cipher suites and of SLH-DSA for JOSE and COSE ended on 12-03, both on the IESG's agenda of 12-17. A new
  individual draft, *A Post-Quantum Profile for Durable Signed Statements in JOSE and COSE*
  (draft-morrison-pq-durable-statements-00, 12-03), concerns signed records relied on for years, as the page's signed AI
  records and its C2PA manifests are; only its abstract was read. ISO/IEC 28033-3 and -4 are still at stage 60.00, NIST
  posted nothing post-quantum, and ETSI, ENISA, the European Commission, ANSSI and CRYPTREC nothing in scope; C2PA 2.5 is
  still current.
- **Works of 2026-12-03** (arXiv's listing of that day in cs.CR, cs.LG, quant-ph, q-bio, q-fin, eess.SP and stat.ML, and
  the ePrint records first made public on 12-02 and 12-03, of which only one, out of scope, was new). None changes a
  figure on the pages. Read at their abstracts: *A fermionic framework for quantum machine learning benchmarks*
  (arXiv:2611.31458, v2 of 11-30) builds classically simulable free-fermion surrogates of QML models, and its fermionic
  surrogate of a generic parameterised circuit ties that circuit in 28 of 31 configurations, in line with the pages'
  claiming no advantage for the QCNN; *ZeroSphere* (arXiv:2612.03530) excludes identifier and signal-strength features
  from its Wi-Fi intrusion protocol and reports signal strength lifting closed-set macro-F1 from 0.916 to 0.992, the
  caution the 5G-NIDD cards state about identifier-like columns; *PQCImplement-Bench* (arXiv:2612.03088) grades
  implementations of FIPS 203 to 205 against NIST's validation vectors, as the Validations page checks its own; *cDMT*
  (arXiv:2612.04196) recalibrates mammography scores across sites without labels from the gap between the two standard
  views, which breast ultrasound does not have, and leaves ranking (the AUC the BUS-BRA and BrEaST checks measure)
  unchanged; and a study of cost-dependent thresholds on IEEE-CIS (arXiv:2612.04292) finds Platt calibration's
  validation gain not holding on its test period.

### Additions of 2026-12-04 (a tenth pass: each use case, page by page)

Read on 2026-12-04, from 09:30 JST, on the owner's choice to start batch 26 with a re-check of every use case: three
readers took two use cases each (finance and DeFi, medical and genomics, telecom and satellite), read the pages' code,
registry entries, documents and reference notes, and searched primary sources dated from 2026-08-01; every finding below
was read again at its source before anything changed. What changed is in the files named; what did not is listed too.

- **Finance.** IBM AML HI-Small has ten days of data, and from day 10 only laundering chains continue: Relvas and Bernardo
  (arXiv:2611.18914v1, 2026-11-13) show that flagging every transfer from that day scores F1 0.482 on Multi-GNN's day
  split, where a point-in-time LightGBM reaches $`0.666 \pm 0.045`$. On this project's test window the same rule scores
  $`2 \times 655 / (1{,}108 + 2{,}321) = 0.382`$, above the linear student's 0.3088 and below the MLP, XGBoost and the
  teacher; the dataset notes state it and `tests/test_r86_finance_tail.py` computes it from the record. Bilgi et al.'s
  99.25% (arXiv:2610.18054v2) is the agreement between their encrypted network and the same network in plaintext with a
  degree-5 polynomial in place of ReLU, over 2,000 test seed edges, and their 63.72 is the ReLU network's F1 (the one they
  encrypt scores 64.70 in plaintext, Table 6); four surfaces said otherwise. ExSTraQt (arXiv:2604.02899v1, a preprint with
  no venue stated) reports $`78.90 \pm 0.23`$ under GFP's split and $`80.89 \pm 0.32`$ under FraudGT's, above the TCEE
  ceiling, with features computed offline; on the owner's choice the same day it became the ceiling (0.789), TCEE's
  77.88 named before it, and its table is cited, not copied, its licence being arXiv's non-exclusive one. TabPFN-4 takes 10 million training rows but only through its hosted API at launch. Unchanged: TCEE (still
  accepted at ICAIF '26), MEGA v3, no AML paper since 2026-08 above 77.88 on edge-level HI-Small F1, OblivDGL (function
  secret sharing, not garbled circuits), and the licences of AMLworld (CDLA-Sharing-1.0) and PaySim (CC BY-SA 4.0).
- **DeFi.** No liquidation classifier on the From Risk to Rescue tables since 2026-08; its licence (CC BY 4.0 on
  DataCite), RED-LIQ v1.1, aave-v3-origin (BUSL-1.1 to MIT on 2027-03-06 or earlier) and Zama's HCU limits are as
  recorded. Newer FHEVM SDK releases exist; the page dates its release line.
- **Medical.** NoduleMNIST3D's split is now described as MedMNIST v2 states it (other nodules, 7:1:2, at the patient level
  by its rule for datasets without an official split, labels by malignancy level) instead of "shares scans across its
  parts", which nothing here measured; the frozen pre-registration keeps its original words. Baltruschat et al.'s
  official-split figures are in Table 6 of the Sci Rep version and its random splits in Table 4 (the card said 5 and 3).
  Gecko's breast task (arXiv:2608.02378v1) is BreastMNIST's own 156 test images, its reference [2] being MedMNIST v2, so
  its 136 of 156 encrypted, at $`128 \times 128`$, is set beside R1b's 135 of 156 at $`28 \times 28`$, a difference of one
  image and not a ranking. BUSI's 145 duplicate groups are those left after the 19 images in groups with conflicting
  labels, at $`r \ge 0.98`$ on $`64 \times 64`$ thumbnails (Al Shafi et al. v3). Unchanged: MedMNIST v2's BreastMNIST
  rows, Diniz et al.'s counts, the chest X-ray comparators' values, every dataset licence (BUSI's authors still publish
  none; the 2026 Zenodo copies tagged CC BY 4.0 were uploaded by others).
- **Genomics.** Chen et al. (J Epidemiol Glob Health, 2026-09-25, PMC13809524, CC BY-NC-ND) report an AUROC of 0.526
  (0.514 to 0.539) for PGS000783 in 12,480 subjects at a Taiwanese hospital with 44 of its 162 SNPs, among the scores that
  did not separate cases from controls significantly; it is named beside the Catalog's two European-ancestry records, not
  as a ceiling. bioETH-PRS is now in *Briefings in Bioinformatics* 27(5), bbag503. Unchanged: the Catalog's records and
  method, pgsc_calc 2.3.0, IGSR's terms, iDASH 2026 (no polygenic-score track).
- **Telecom.** Isha et al. (arXiv:2608.04047v1) classify seven attacks and a normal channel, eight classes like this
  model's but only three of the same attacks (intercept-resend, photon-number splitting, Trojan horse); the registry and
  both cards said "this model's eight classes". Unchanged: Al-Kuwari et al.'s classes (the page's), ePrint 2026/1282, the
  withdrawal of arXiv:2512.05069, no public capture of a real QKD attack (Q-TRACE releases emulated BB84 links), no
  peer-reviewed 5G-NIDD federation by base station, the pinned 5G-Attacks commit, and every dataset licence.
- **Satellite.** Khmelev et al.'s 2024 session was analysed again by Ivchenko, Khmelev, Kurochkin and Trushechkin (Entropy
  28(11), 1194, arXiv:2608.09793v2): 271,670 bits analytically and 277,100 numerically under collective attacks with the
  detectors' mismatch, which costs "less than 9%"; the 2024 formula is called preliminary. The Network tab and the
  document now say so, and that the 629,000 bits the table compares with are the 2024 analysis's figure rather than a key
  without the mismatch; the table itself is unchanged, pending the owner's view. OpsSatNet (Sensors 26(19):6126,
  2026-09-27, CC BY 4.0) reports F1 $`0.960 \pm 0.009`$ on OPS-SAT-AD's 529 test segments and a plain CNN at AUC-ROC 0.995,
  but no AUC PR, so the page's AUC PR ceiling stands and the figure's card names it. ESA-ADB's DMLR version (read in full
  on 2026-12-04, on the owner's approval of the download) states where its 0.007 floor came from: set by hand, by a
  manual analysis it calls highly subjective, of the training data's smoothed errors on page 51 and of the validation
  set's reconstruction errors on page 55, with Table 15 listing the parameter. The registry, the trainer's note, the
  record, both satellite cards and the event-count investigation said the paper did not show the floor was chosen
  without the test half; they now say it was set by hand and where, and the floor here is still chosen on the validation
  months by a stated rule (`tests/test_r86_esa_adb_floor_origin.py`). A 2026 workshop paper questions the physical validity of OPS-SAT-AD's
  nominal labels (doi:10.1109/MetroAeroSpace69299.2026.11646708, July 2026; only its title was read). Unchanged: OPS-SAT-AD
  Table 3, ESA-ADB's Tables 4, 18 and 1, Sun et al.'s budget, Jinan-1's passes, SatQuMA at 04c205a, ETSI's latest QKD
  deliverable (GS QKD 020 V1.1.1), and no satellite QSDC work since 2026-08.
- **HE parameters.** Hou, Jiang and Ogilvie's merged CRYPTO 2026 paper (ePrint 2026/279 and 2026/366, read at their
  abstracts; the full texts sit behind a bot check) find ring-structure hybrid attacks gaining up to 14.2 bits on
  sparse-secret RLWE and about 1 bit on ML-KEM. This project's sets use uniform ternary secrets, so the sparse-secret gap
  does not apply; whether a dense-secret gap of about a bit applies to the $`N = 8192`$ set at 202 bits, which sits at the
  HE Standard's post-quantum limit with no margin, the abstracts do not say.

### Additions of 2026-12-05 (an eleventh pass: what changed since the ninth, 2026-12-03 21:30 JST)

Read on 2026-12-05 between 00:28 and 00:45 UTC at primary sources (the package registries, GitHub releases and the
advisory database, OSV, RustSec, NIST CSRC, the IETF Datatracker, the RFC Editor, ISO's committee pages, the C2PA
specification site and arXiv's listings), for the pinned dependencies and the standards these pages cite.

- **filelock.** GitHub's reviewed database published 30 advisories on 2026-12-04 (5 medium, 25 low: races on a shared
  lock directory and Windows oplocks) that cover the 4.2.9 both Python locks held, transitively through huggingface-hub
  and torch; all are fixed in 4.3.0 (one in 4.2.12). The locks now take 4.3.3 (`requirements-ai.txt` sets a floor,
  `requirements-gpu.txt` pins it, as that tier pins every input), and nothing else moved. OSV held only the CVE aliases
  that day, so the lockfile scan had not flagged them yet. The page's bundle has no Python.
- **cryptography 51.0.1** (2026-12-04) fixes two regressions of 51.0.0 in Fernet and MultiFernet; nothing here uses
  Fernet, so the locks keep 51.0.0, and the ninth pass's "no successor" is superseded by this line.
- **Polytune.** GHSA-49vp-5r6p-c323 is still unpublished (the advisory API answers 404 and OSV has no record), and the
  pin is still the fixed `0ceb86e7`; two open pull requests (sine-fdn/polytune#614 and #615) turn panics on a malformed
  peer message into errors, so a deviating party could crash an honest one without reaching its inputs or the output.
  In this tab both parties are one page, so that is a crash of the visitor's own tab.
- **Unchanged.** onnxruntime-web 1.31.1, node-seal 7.0.0, the noble packages, Transformers.js 4.3.2, WebLLM 0.2.89,
  React 18.3.1, react-router 7.18.7, Vite 6.4.6, marimo 0.26.1 and the walkthrough's Pyodide v314.0.0 are the pinned
  versions with no advisory against them. ACVP-Server v1.1.0.44 (2026-12-01) lists no ML-KEM or ML-DSA change from the
  v1.1.0.43 vectors the validations page runs.
- **Standards, no change.** FIPS 206 and HQC have no draft at CSRC; SP 800-227 and IR 8547 are as recorded;
  draft-ietf-tls-mlkem is with the RFC Editor (In Progress) and draft-ietf-ipsecme-ikev2-mlkem-09 has no RFC number yet;
  ISO/IEC 28033-3 and -4 are at stage 60.00 (part 4's publication date reads 2026-12, not yet published); C2PA is at 2.5.
  On 2026-12-04 draft-ietf-mls-pq-ciphersuites and draft-ietf-cose-sphincs-plus moved to "Waiting for AD Go-Ahead" with
  IANA's review open, still on the 2026-12-17 telechat.
- **No contradiction found** with the README or the models document: none of the sixteen arXiv works they cite was
  revised after 2026-12-03, and the PGS Catalog (release 2026-11-24) still holds two performance records for PGS000783.

### Additions of 2026-12-06 (a twelfth pass: what changed since the eleventh, 2026-12-05 00:45 UTC)

Read on 2026-12-06 at primary sources (npm and PyPI, GitHub releases and tags, the advisory databases and OSV, the
arXiv API, the IETF Datatracker), for the pinned dependencies, the works the pages cite and the standards they name.

- **node-seal 7.1.0** was released on 2026-12-05 (the GitHub release at 23:16 UTC, npm at 23:33 UTC with a provenance
  attestation): SEAL 4.7.3 from s0l0ist's fork at `cff6afe`, both WASM builds needing SIMD128, CKKS encoding refusing
  NaN and infinities, `jsArrayFromVecModulus()` and `vecFromArrayModulus()` renamed, and `Ciphertext.correctionFactor()`
  returning BGV's correction factor as a `bigint` (its `CHANGES.md` at the tag). `clientFHE.ts` calls none of these.
  The lock keeps 7.0.0 for now, so `scripts/audit_deps.sh seal` fails until it moves: the upgrade, and when it is made
  beside the FHE.org poster's freeze until its notification, is the owner's to choose.
- **huggingface-hub 2.5.0 (2026-11-26) and 2.6.0 (2026-12-04)**, missed by the eleventh pass; the locks hold 2.4.0.
  2.6.0's #5403 refuses a commit hash or ETag from the server that would name a path outside the cache, which a broken
  or malicious `HF_ENDPOINT` could otherwise cause (its release notes: no change for huggingface.co users). No advisory
  names it. Only the Python side (publishing and training) uses it; the page has no Python.
- **Pre-releases, not adopted:** Transformers.js 4.4.0-next.1 (2026-11-25) and scikit-learn 1.10.0rc1 (2026-12-01).
- **Papers since 2026-11-20:** none changes a ceiling, baseline or claim the pages cite. DOiT (arXiv:2611.27809v1)
  concerns account selection at equal review capacity, not transaction-level F1 on HI-Small, so finance's ceiling
  stands; Xue and Covey's v2 (arXiv:2605.03951v2, 2026-12-02) gives about 10 percent more time than one module where
  v1 gave 16 (the table above now says so; no page cites it).
- **Standards:** CycloneDX 1.7.2 is still the latest release and 2.0 is untagged; master's cryptography registry gained
  HQC, FrodoKEM, Falcon, Classic McEliece and BIKE on 2026-12-04 (#1264), and this repository's schemas stay pinned to
  1.7.2. draft-ietf-mls-pq-ciphersuites-08: IANA's review moved to "Not OK" on 2026-12-03 and expert reviews were
  assigned on 2026-12-04; still on the 2026-12-17 telechat. draft-ietf-tls-mldsa-06 has been held in the RFC Editor
  queue since 2026-11-24 pending an IAB appeal.
- **Unchanged:** onnxruntime-web 1.31.1, the noble packages, WebLLM 0.2.89, marimo 0.26.1, React 18.3.1,
  react-router 7.18.7, Vite 6.4.6, the walkthrough's Pyodide v314.0.0, Polytune at `0ceb86e7` (GHSA-49vp-5r6p-c323
  still unpublished), Lattigo v6.2.0, cryptography 51.0.1, torch 2.15.0 and filelock 4.3.3; OSV over the locked
  packages finds only the three IDs `osv-scanner.toml` accepts.
- **The same day, in a browser:** the regulatory clock's six new rows (ASD's ISM of December 2026, the ECCG's ACM v3,
  COM(2026) 965 and MAS's P019-2026), recorded in `docs/pqc-roadmap.md`.
