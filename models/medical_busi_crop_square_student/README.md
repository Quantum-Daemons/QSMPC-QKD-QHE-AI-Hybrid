---
license: other
license_name: training-data-without-a-licence
tags:
- breast-ultrasound
- ckks
- homomorphic-encryption
- research-only
---

# BUSI lesion-crop square student (fully encrypted) (research only)

**Not for clinical use.** A tiny CNN for benign/malignant classification of breast-ultrasound **lesion crops**, small
enough to run under CKKS homomorphic encryption. It is the architecture of the QSH project's published BreastMNIST
square student (fully encrypted) (`medical_fl.square_student`), retrained on lesion crops of BUSI instead of BreastMNIST's whole frames, as pre-registered in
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

1 conv block (1->4 channels, 3x3, padding 1, batch norm folded), square, 2x2 average pool, dense 196->2; 14x14 input, end to end under CKKS. Cross-entropy weighted by the fitting part's label counts, `TrainConfig(epochs=120, batch_size=32, lr=2e-3,
patience=25)`, the epoch kept by validation AUC, seeds 0 to 4 on the CPU; this is seed 0, the best by validation
AUC. No threshold is folded into the head: the decision is the argmax, class 0 malignant, class 1 normal or benign.

## Measured, malignant-class AUC

| Test set | This seed | 95 percent interval | Five seeds, mean | Lowest seed | Highest seed |
|---|---|---|---|---|---|
| BUSI validation (internal) | 0.914 | - | 0.905 | 0.898 | 0.914 |
| BUS-BRA lesion crops, 1,875 images | 0.741 | 0.711 to 0.770 | 0.754 | 0.741 | 0.763 |
| BrEaST-Lesions-USG lesion crops, 256 images | 0.666 | 0.600 to 0.732 | 0.690 | 0.666 | 0.709 |
| BreastMNIST test split, 156 whole frames | 0.574 | - | 0.563 | 0.506 | 0.592 |

Intervals are 95 percent, from 2,000 patient resamples. The external sites were never fitted on. **On whole frames it
falls**, so it is for lesion crops only; the QSH medical page keeps its whole-frame students.

## Beside the published student

The published BreastMNIST square student (fully encrypted), trained on whole frames, scores 0.556 on the same BUS-BRA
crops and 0.627 on the same BrEaST crops. All three pre-registered criteria held: both external
gains at least 0.05, and the CKKS check below.

## Under CKKS

Its `weights.json` through the QSH page's own CKKS modules (node-seal) on every BrEaST crop: A2: largest logit difference 2.4e-05, 0 decisions changed; B: largest logit difference 3.7e-06, 0 decisions changed.

## Credits

BUS-BRA: W. Gomez-Flores, M. J. Gregorio-Calas and W. C. de Albuquerque Pereira, Medical Physics 51(4):3110-3123 (2024),
doi:10.1002/mp.16812, CC BY 4.0. BrEaST-Lesions-USG: A. Pawlowska et al., The Cancer Imaging Archive (2024),
doi:10.7937/9WKK-Q141, CC BY 4.0. Record: `docs/measurements/medical-busi-crop-students-2026-11-29.json` in the QSH
repository.
