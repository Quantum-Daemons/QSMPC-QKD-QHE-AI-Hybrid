# What could close the medical encoder head's gap: methods read at source, proposed to the owner (2026-11-30)

The medical encoder-head pre-registration
([`medical-encoder-head-preregistration.md`](medical-encoder-head-preregistration.md)) failed its criterion 1 on
2026-11-30 (`docs/measurements/medical-encoder-head-2026-11-30.json`). Its last paragraph, the owner's instruction of
that day, asks for a search of the 2026 literature and practice for methods that address the failure, each read at
its source, and a proposal to the owner before the page keeps its students. This note is that search and proposal.
Nothing fitted under the frozen pre-registration is changed; a method the owner chooses is pre-registered anew.

## The failure, from the record

| Arm | Representation the square head reads | Mean test AUC, seeds 1 to 5 |
|---|---|---|
| Control (the page's fully encrypted square student, refitted) | none: the student runs end to end under CKKS | 0.8435 |
| Candidate | a 64-value latent of a convolutional autoencoder trained on the 546 training images by pixel reconstruction | 0.8326 |
| Reference, never for the page | the teacher's 512 pooled features | 0.9005 |
| Teacher (ResNet-18, no pretrained weights) | - | 0.915 |

The threshold was 0.8875. The same head reaches 0.9005 on the teacher's features, so the head and CKKS are not what
limits the candidate: the representation is. Only the head's seed varied; the encoder had one seed.

## What the sources say

Each was read at the page named, on 2026-11-30. Those marked (re-read) were read again by the agent that wrote this
note, the figures quoted from them checked against the source's own table.

- **Reconstruction is the wrong objective for frozen features.**
  - Balestriero and LeCun, "How Learning by Reconstruction Produces Uninformative Features For Perception", ICML 2024
    (arXiv:2402.11337v1). Reconstruction spends its capacity on the directions of the most pixel variance, and the
    features perception needs are learnt last.
  - Ivezic et al., "Pretext Matters: An Empirical Study of SSL Methods in Medical Imaging", arXiv:2603.22649v1
    (2026-03-23) (re-read). Pre-trained on 4.7 million ultrasound frames, frozen and probed linearly over five seeds,
    MAE has the lowest AUROC of the three methods on all eight ultrasound tasks of its Table 2; on BUS-BRA it scores
    76.63 against 77.92 (DINOv3-style) and 76.78 (I-JEPA).
- **Label-free learning on BreastMNIST alone lands near the control.** Bundele et al., "Evaluating Self-Supervised
  Learning in Medical Imaging", arXiv:2412.19124v2 (2025-07-26), BMVC 2025 (re-read). The setting is $`64 \times 64`$, each
  dataset's own training split, 400 epochs, batch 256, and a linear probe on frozen features (solo-learn). Table 4,
  BreastMNIST AUC from random initialisation:
  - ResNet-50: SimCLR 85.56, MoCo v3 80.93, Barlow Twins 67.44, NNCLR 63.59, DINO 62.23, VICReg 58.48, BYOL 53.18,
    ReSSL 51.65; supervised 88.99.
  - ViT-S: VICReg 86.23, SimCLR 80.17, MoCo v3 80.03; DINO and BYOL 50.00.
- **A teacher distils into a small student on small data when both see the same views.** Beyer et al., "Knowledge
  distillation: A good teacher is patient and consistent", CVPR 2022 (arXiv:2106.05237v2) (re-read).
  - A teacher whose outputs are computed once, on fixed images, leads to strong overfitting on small datasets.
  - "Function matching" (the student and the teacher see the same augmented view, with mixup) generalises best.
  - On Flowers102 a ResNet-50 student reaches 77.51% after 1,000 epochs, 92.83% after 10,000 and 96.93% after
    1,000,000, against its teacher's 97.82%. On Pet37 it reaches 91.06% at 30,000 against the teacher's 91.03%.
  - The candidate's head was trained the fixed way: on the teacher's argmax labels of the clean training images.
- **Distillation is not a gain by itself on this dataset.** Ren, Gu and Liu, "MedAlmighty", Frontiers in AI 8
  (2025-08-12), PMC12378157 (re-read). Distilling DINOv2 ViT-B/14 into a ResNet-50 scores a BreastMNIST AUC of
  $`0.837 \pm 0.03`$, against 0.883 for the ResNet-50 alone and 0.893 for frozen DINOv2 ViT-B/14.
- **Soft labels help when the teacher is queried on fresh inputs.**
  - Hinton, Vinyals and Dean, arXiv:1503.02531.
  - Dey et al., "Rethinking Dataset Distillation: Hard Truths about Soft Labels", CVPR 2026 oral
    (arXiv:2604.18811v1).
  - The teacher here agrees with the truth on all 546 training images, so its probabilities on those images are
    likely near one-hot [inference; to be measured before any fit].
- **The split design is published, with general-purpose encoders.** Gecko (Wei et al., arXiv:2608.02378v1,
  2026-08-03) (re-read):
  - The client runs a frozen ImageNet encoder in the clear, and one linear layer runs under CKKS (Lattigo, $`N = 8192`$).
  - On BreastMNIST's own test split at $`128 \times 128`$ (its reference [2] is MedMNIST v2, and it keeps the original
    split) it scores 87.18% accuracy (136 of 156), against 87.82% (137 of 156) for its plaintext baseline, in 413 ms;
    re-read on 2026-12-04, when R1b, chosen later, answered 135 of the same 156 at $`28 \times 28`$.
  - Kim et al. (MICCAI 2025, arXiv:2506.15258) run a whole supervised CNN under HE on a VQGAN latent.
  - No design found distils a task teacher into the client's encoder.
- **The BreastMNIST context.** The MedMNIST v2 benchmark's test AUCs:
  - ResNet-18 at $`28 \times 28`$: 0.901.
  - ResNet-50 at $`28 \times 28`$: 0.857.
  - Google AutoML Vision: 0.919.
- **More unlabelled ultrasound under CC BY 4.0.** BUS-UCLM (Vallez et al., Mendeley Data, version 3 of 2025-01-27,
  doi:10.17632/7fvgj4jsp7.3, CC BY 4.0 per its record in Mendeley's public API) (re-read): 683 images of 38 patients,
  not held here when this was written; fetched on the owner's approval of 2026-11-30. BUS-BRA and BrEaST-Lesions-USG (both CC BY 4.0) are held. BUSI stays excluded, having no licence.

## Proposals

The ranges are inferences from the sources above, not measurements. Each proposal refits the control as before and
keeps the margin of 0.044.

| | Proposal | Encoder trained without labels | Expected mean test AUC [inference] | Cost |
|---|---|---|---|---|
| P1 | Distil the teacher's pooled features into a small client CNN by function matching | no | 0.86 to 0.90 | GPU, under an hour |
| P2 | SimCLR (VICReg second) on BreastMNIST's training images plus unlabelled CC BY ultrasound | yes | 0.83 to 0.88 | GPU, about an hour; data preparation |
| P3 | Train the square head on the teacher's soft labels of fresh augmented views, one fixed temperature | n/a (a head recipe) | +0.00 to +0.02 on the same encoder | minutes |
| P4 | A fixed scattering transform ($`J = 2`$, $`L = 8`$: 3,969 values), no training, as a floor | yes | 0.78 to 0.86 | minutes |

- **P1.**
  - *Encoder.* About 0.3 M parameters: three stages of two $`3 \times 3`$ convolutions (32, 64, 128 channels), batch
    normalisation folded at export, global average pooling, and a 128-value latent. A training-only linear map
    regresses the teacher's standardised 512 features (FitNets, Romero et al., ICLR 2015).
  - *Views.* The teacher and the student see the same augmented, mixed view on every step. There is no vertical
    flip, since the shadow below a lesion carries information [inference].
  - *Budget and seeds.* A schedule of thousands of epochs, the epoch chosen by validation feature loss, which uses no
    labels; five encoder seeds.
  - *What it changes.* The question becomes "a teacher-guided client encoder" instead of a label-free one. The
    reference's reason for never going to the page (a client running the teacher's layers already holds its decision)
    applies in degree, though the client runs only a small network fitted to the teacher's features.
- **P2.** It keeps the original question.
  - *Data.* BreastMNIST's 546 training images, without labels, and a pool with BUS-UCLM and a declared half of
    BUS-BRA's patients, all resized whole to $`28 \times 28`$. The other half of BUS-BRA and all of BrEaST stay unseen for a
    reported, not judged, external figure. At most one image a patient in a batch.
  - *Selection.* The epoch chosen by RankMe (Garrido et al., ICML 2023), without labels, with collapse floors
    declared first.
  - *Prior.* Bundele et al. put the 546-image route near the control, so reaching 0.8875 is unlikely without the pool.
- **P3.** The head recipe for P1 and P2. Before any fit, the record gives the teacher's maximum probability and entropy
  on the training, validation and augmented views. A diagnostic arm applies it to the existing autoencoder's latent,
  which isolates the labels' effect.
- **P4.** A deterministic floor that separates what is learnt from what the architecture gives. There is no
  breast-ultrasound evidence for it. Its filters must be spatial to run under onnxruntime-web, and the truncation error
  is measured first.

**Recommended:** one pre-registration with P1 and P2 as two arms, each judged against the threshold with Holm's
correction across the two, P3 as both heads' recipe, and P4, the autoencoder with P3 and a pixel-PCA head as
diagnostics that never go to the page. BreastMNIST's validation and test images are never used in self-supervised or
distillation training. P1 carries the best chance of reaching 0.8875; P2 answers the original question with more data.

## Not proposed

- **A bigger, denoising or masked autoencoder, or a VQGAN latent.** Against reconstruction: Balestriero and LeCun;
  Ivezic et al.
- **DINO or BYOL from scratch at this scale.** Both collapsed to 0.50 on BreastMNIST in Bundele et al.
- **Pretrained encoders.** They break the teacher's no-pretrained rule, and frozen DINOv2 scores 0.853 to 0.893
  (MedAlmighty), below the 0.9005 the teacher's features give.
- **LeJEPA's official code.** CC BY-NC 4.0; a loss written from the paper would be needed.

## The second search (the owner's request of 2026-11-30)

Related fields and the latest unsupervised methods, read at source on 2026-11-30; (re-read) as above.

- **Tiny networks learn far more from a teacher than from their own self-supervised objective.** TinySSL (Wilson,
  arXiv:2605.08241v1, 2026-05-07) (re-read), Table 1: a 396 K-parameter MobileNetV2-0.35 on CIFAR-100, linear probe over
  three seeds: SimCLR 44.45, SEED 61.71, CA-DSSL 62.70, supervised 66.68; BYOL and DINO collapse (5.29 and 3.85).
- **Reusing the teacher's classifier is the strongest feature distillation.** Sun et al., "Logit Standardization in
  Knowledge Distillation", CVPR 2024 (arXiv:2403.01427v1) (re-read), Table 2, CIFAR-100, teacher ResNet32x4 at 79.42,
  student ResNet8x4 at 72.50 alone: SimKD (Chen et al., CVPR 2022, the teacher's classifier reused on aligned student
  features) 78.08, FitNet 73.50, CRD 75.51, ReviewKD 75.63, KD 73.33. Here the reused classifier makes the encrypted
  head one linear map, the page's depth-1 CKKS path, which is the Round 34 trigger's literal head.
- **Self-supervised learning has lost to labels on ultrasound.** Huang et al., CVPR 2024 (arXiv:2307.08919v3)
  (re-read): on TMED-2 (echocardiography, 353,500 unlabelled images) the gain in balanced accuracy over the best
  labelled-only baseline is -7.8 for SimCLR, -18.8 for MoCo, -10.1 for SwAV and -0.2 for MixMatch.
- **The one label-free BreastMNIST figure near the threshold is unreplicated.** AMIMV-SSL (Sharma, Kodi and
  Padmanabhan, arXiv:2604.01947v1, 2026-04-02) (re-read) reports 88.37 with a ResNet-50 at 64 px; its baseline columns
  are Bundele et al.'s Table 4 values exactly, so they were copied rather than re-run.
- **A quadratic head converted from a ReLU head stays close; a plain square is less stable.** Quad4FHE (Li, Wu and Miao,
  arXiv:2605.22237v2) (re-read): on frozen representations, within 0.41 points of the ReLU head on 6 of 7 tasks and
  within 1.15 on all 7, while "Square remains much less stable".
- **BreastMNIST's test split shares near-duplicates with its training split, and it barely moves the AUC.** BreastMNIST
  is built from BUSI (MedMNIST v2's reference), and Al Shafi et al. (arXiv:2603.01295v3, 2026-10-30) (re-read) find
  the 327 listed duplicates left once the 19 in groups with conflicting labels are dropped form 145 groups, so that under image-level splits 32.5% of BUSI test images have a
  duplicate or a same-patient image in training. Measured here on 2026-11-30 at $`28 \times 28`$
  (`docs/measurements/breastmnist-near-duplicates-2026-11-30.json`): 52 of the 156 test images (33.3%) have a training
  or validation image at Pearson $`r \ge 0.98`$ (48 against the training images alone), and 16 differ from their
  closest one by under 2 grey levels on average. Without those 52, on the 104-image judging set, the teacher scores
  0.9134 (0.9146 on all 156) and the page's square student 0.8219 (0.8198); so the duplicates do not inflate these two
  models' figures materially.
- **More breast ultrasound under CC BY 4.0, read at each repository's API on 2026-11-30.** BUSI_WHU v3 (Mendeley
  k6cpmwybk3, 2025-07-23, 927 images, 128 MB) and Rodrigues 2017 (Mendeley wmy84gzngw, 250 images, 3.3 MB). MedMNIST+
  (Zenodo 10519652, v3.0, CC BY 4.0) holds BreastMNIST at 64 px with the same splits (2.8 MB). General ultrasound:
  FETAL_PLANES_DB, HC18, PSFHS, the African fetal planes set, TN5000 and FASS (all CC BY 4.0, about 3.8 GB in all).
  Excluded: UDIAT, OASBUD, QAMEBI and BUSV (non-commercial), BUS-CoT and BUS_UC (images taken from sources whose terms
  forbid it), and any pool containing BUSI.

### Revised proposals

| | Arm | Label-free | Expected mean test AUC [inference] |
|---|---|---|---|
| R1a | A student CNN (about 1 M parameters, $`28 \times 28`$) trained to the teacher's 512 pooled features by function matching through a training-only projector; head: the teacher's own classifier composed with that projector, one linear map under CKKS at depth 1 | no | 0.86 to 0.91 |
| R1b | The same encoder with the square head, trained on the teacher's soft labels of fresh views | no | 0.85 to 0.90 |
| R2 | A SimCLR-family encoder on an unlabelled breast-ultrasound pool (BreastMNIST's training images, BUS-UCLM, BUSI_WHU, Rodrigues and a declared half of BUS-BRA's patients), the square head on soft labels | yes | 0.84 to 0.89 |
| R3 | R2's encoder distilled without labels into a small client CNN | yes | R2 minus 0 to 0.03 |

Diagnostics, reported and never judged: the AUC on the 104 test images without a near-duplicate, a resolution sweep
(28 and 64 px), and test-time augmentation with the training augmentations only (TTA has hurt MedMNIST models, Medeiros,
arXiv:2604.09697). Judged arms take Holm's correction; five seeds for every learned encoder, since the first run had
one; a paired DeLong comparison with the control is reported.

## The owner's choice

On 2026-11-30 (panel), the owner is considering the recommended pre-registration (P1 and P2 as two arms, P3 as their
heads' recipe) and asked first for a wider search: related fields and the latest unsupervised methods, each
fact-checked at its source, with large-scale checks on the development machine where a method needs them. The owner
approved downloading BUS-UCLM for unlabelled pretraining, and chose to hold batch 19's pull request until the new
pre-registration's results, so that one pull request carries both.

After the second search (the section above), on the same day (panel): R1a, R1b, R2 and R3 are judged and R2g reported;
MedMNIST+ BreastMNIST at 64 px, BUSI_WHU v3, Rodrigues 2017 and the six general-ultrasound sets are downloaded; R1a may
go on the page if it passes, saying what it is; and the arms are judged on the 104 test images without a near-duplicate
(the owner chose this over the 156 recommended). Having read the draft, the owner had it frozen with criterion 1(b), the
paired DeLong test under Holm, judged, and approved the GPU job:
[`medical-encoder-head-second-preregistration.md`](medical-encoder-head-second-preregistration.md).

**Outcome (2026-11-30).** R1b, the 4.7 MB encoder distilled from the teacher's features with the square head, met every
criterion of the second pre-registration on the 104 judging images (AUC 0.9091, five seeds' mean, against the
control's 0.8393), went to the Hub and to the medical page as a teacher-guided encoder; R1a is reported only. On two
sites it was not trained on, pre-registered next, it holds at BUS-BRA's unseen patients and not at BrEaST
(`docs/models-and-benchmarks.md`).
