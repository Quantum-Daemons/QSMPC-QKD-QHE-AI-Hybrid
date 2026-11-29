# Data card: BUSI, as the BUSI-crop students were trained on it

Written on 2026-11-29 before the two BUSI-crop students (`models/medical_busi_crop_student/`,
`models/medical_busi_crop_square_student/`) were staged on the Hub, on the owner's choice of that day (an EDA and a data
card first; private until the owner approves public). Every figure is from the download's manifest or from the run's
record, `docs/measurements/medical-busi-crop-students-2026-11-29.json`.

## Source

| | |
|---|---|
| Dataset | BUSI, the Breast Ultrasound Images Dataset |
| Article | Al-Dhabyani, Gomaa, Khaled and Fahmy, Data in Brief 28:104863 (2020), doi:10.1016/j.dib.2019.104863 |
| Collected | 2018, from 600 women aged 25 to 75 (the Kaggle copy's description, citing the article) |
| Copy used | Kaggle `aryashah2k/breast-ultrasound-images-dataset`, a third-party re-upload last updated 2021-03-14, fetched with the Kaggle API on 2026-11-29 |
| Archive | 204,421,470 bytes, equal to Kaggle's listing; SHA-256 `7fffc86a517934da55021f66641d81383058d26a30adb0ffab3780ca7e52d57d` |

## Licence

BUSI's authors publish no licence; the authors' own download page sits behind a CAPTCHA. The Kaggle re-upload is
tagged CC0-1.0 by its uploader, who is not an author, so the tag grants no rights the uploader does not hold. No BUSI
image, crop or per-image figure is shipped by this repository, and models trained on it are staged privately; whether
they become public is the owner's decision, made knowing this.

## Contents

780 RGB PNG images in three folders: 437 benign, 210 malignant, 133 normal; 798 masks (763 images with one, 16 with two,
one with three; normal images carry empty masks). Widths 190 to 1,048 pixels (median 564), heights 310 to 719 (median
474). No patient identifier.

## Known defects

Pawlowska et al. (Data in Brief 48:109247, 2023) report 155 duplicate images, 70 axillary images, and text, calliper or
overlay marks in about 130 of 529 de-duplicated cases, often over the lesion. BreastMNIST is built from BUSI's frames
without a stated de-duplication.

## As used for the crop students

Benign and malignant images only (647). Images whose 64-bit difference hashes differed in at most 2 bits were grouped
before any split: 74 groups held more than one image, 79 duplicates were removed and 10 images in groups carrying both
labels were dropped, leaving 558 (199 malignant). Split by image, within each label: 446 fitted on (159 malignant), 112
validated (40 malignant). Each lesion box is its masks' union widened by 0.12 of its size on each side. Axillary images
and overlays were not screened. Near-duplicates the hash misses may cross the split, so the validation figure is
internal only; the students' claims rest on BUS-BRA and BrEaST-Lesions-USG, which were never fitted on.
