---
license: other
license_name: training-data-without-a-licence
tags:
- breast-ultrasound
- ckks
- homomorphic-encryption
- research-only
---

# BUSI lesion-crop CKKS student (research only)

**Not for clinical use.** A tiny CNN for benign/malignant classification of breast-ultrasound **lesion crops**, small
enough to run under CKKS homomorphic encryption. It is the architecture of the QSH project's published BreastMNIST
CKKS student (`medical_fl.student`), retrained on lesion crops of BUSI instead of BreastMNIST's whole frames, as pre-registered in
`references/medical-busi-crop-students-preregistration.md` (QSH repository, Round 86, batch 14).

## Training data and its licence

BUSI (Al-Dhabyani, Gomaa, Khaled and Fahmy, Data in Brief 28:104863, 2020, doi:10.1016/j.dib.2019.104863), fetched from
the Kaggle re-upload `aryashah2k/breast-ultrasound-images-dataset`. **BUSI's authors publish no licence.** The re-upload is
tagged CC0-1.0 by its uploader, who is not an author, so that tag grants no rights the uploader does not hold. These
weights are staged privately for that reason; publishing them is the project owner's decision. BUSI is known to carry
duplicate images, axillary images and overlays (Pawlowska et al., Data in Brief 48:109247, 2023). Its data card, with
the EDA: `references/medical-busi-data-card.md` in the QSH repository.

Benign and malignant images only. Each lesion is the union of its masks, its box widened by 0.12 of its size on each
side, the crop resized to 28x28 by cubic spline, scaled to [-1, 1], then area-resized to 14x14. Before any split, images
whose 64-bit difference hashes differ in at most 2 bits were grouped: 79 duplicates
were removed and 10 images in groups carrying both labels were dropped, leaving
558; 446 were fitted on (159 malignant) and 112
validated (40 malignant), split by image (BUSI has no patient identifier).

## Recipe

1 conv block (1->4 channels, 3x3, padding 1), ReLU, 2x2 average pool, dense 196->16, ReLU, dense 16->2; 14x14 input. Cross-entropy weighted by the fitting part's label counts, `TrainConfig(epochs=120, batch_size=32, lr=2e-3,
patience=25)`, the epoch kept by validation AUC, seeds 0 to 4 on the CPU; this is seed 4, the best by validation
AUC. No threshold is folded into the head: the decision is the argmax, class 0 malignant, class 1 normal or benign.

## Measured, malignant-class AUC

| Test set | This seed | 95 percent interval | Five seeds, mean | Lowest seed | Highest seed |
|---|---|---|---|---|---|
| BUSI validation (internal) | 0.922 | - | 0.917 | 0.911 | 0.922 |
| BUS-BRA lesion crops, 1,875 images | 0.742 | 0.708 to 0.772 | 0.739 | 0.730 | 0.745 |
| BrEaST-Lesions-USG lesion crops, 256 images | 0.656 | 0.588 to 0.718 | 0.648 | 0.633 | 0.668 |
| BreastMNIST test split, 156 whole frames | 0.601 | - | 0.599 | 0.551 | 0.694 |

Intervals are 95 percent, from 2,000 patient resamples. The external sites were never fitted on. **On whole frames it
falls**, so it is for lesion crops only; the QSH medical page keeps its whole-frame students.

## Beside the published student

The published BreastMNIST CKKS student, trained on whole frames, scores 0.545 on the same BUS-BRA
crops and 0.570 on the same BrEaST crops. All three pre-registered criteria held: both external
gains at least 0.05, and the CKKS check below.

## Under CKKS

Its `weights.json` through the QSH page's own CKKS modules (node-seal) on every BrEaST crop: page_context: largest logit difference 4.4e-09, 0 decisions changed.

## Credits

BUS-BRA: W. Gomez-Flores, M. J. Gregorio-Calas and W. C. de Albuquerque Pereira, Medical Physics 51(4):3110-3123 (2024),
doi:10.1002/mp.16812, CC BY 4.0. BrEaST-Lesions-USG: A. Pawlowska et al., The Cancer Imaging Archive (2024),
doi:10.7937/9WKK-Q141, CC BY 4.0. Record: `docs/measurements/medical-busi-crop-students-2026-11-29.json` in the QSH
repository.
