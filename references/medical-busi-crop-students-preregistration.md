# Pre-registration: the two BreastMNIST students retrained on BUSI's lesion crops, tested on two other sites

Written and committed on 2026-11-29, on the owner's choices of 2026-11-28 ("Use BUSI anyway") and 2026-11-29 (download
BUSI through the Kaggle API; a student retrained on it may be published if the results warrant, with the licence caveat
on its card), and frozen at its SHA-256 in the script before any model below is fitted.

## What is known, said first

The two published students (`medical_fl.student`, the CKKS student; `medical_fl.square_student`, the fully encrypted
square student) were distilled from the ResNet-18 teacher on BreastMNIST's whole frames, 28x28 resizes of BUSI. On
other sites they fall: on BUS-BRA's whole images their AUC is 0.61 and 0.59, on BrEaST-Lesions-USG's 0.49 and 0.63, and
on lesion crops with a margin of 0.12 of the box 0.545 and 0.556 on BUS-BRA and 0.570 and 0.627 on BrEaST
(`docs/measurements/medical-breast-framing-normalisation-second-site-2026-11-28.json`). Wang et al. 2026 (Diagnostics
16:1537) trained on BUSI's lesion crops with a 12 percent margin and reached 0.74 to 0.81 on BUS-BRA and BrEaST.

Read before this was written, and nothing else of BUSI: the Kaggle copy `aryashah2k/breast-ultrasound-images-dataset`
(a third-party re-upload, 204,421,470 bytes, SHA-256
`7fffc86a517934da55021f66641d81383058d26a30adb0ffab3780ca7e52d57d`) holds 780 RGB images (437 benign, 210 malignant,
133 normal), 190 to 1,048 pixels wide and 310 to 719 tall, with 798 masks (763 images with one, 16 with two, one with
three). BUSI's authors (Al-Dhabyani et al., Data in Brief 28:104863, 2020) publish no licence; the re-upload's CC0-1.0
tag is its uploader's, who is not an author, and grants no rights the uploader does not hold. BUSI carries duplicate
images, axillary images and overlays (Pawlowska et al., Data in Brief 48:109247, 2023).

## The question

Do the two students, with their architectures and training recipe unchanged, trained on BUSI's lesion crops instead of
BreastMNIST's whole frames, score better on lesion crops from two other sites, and do their CKKS paths still agree
with their plaintext networks?

## The data

- **BUSI**, benign and malignant images only (a normal image has no lesion to crop). Each image is read with Pillow's
  `convert("L")`; its lesion is the union of all its masks (pixels above 127), its box that union's extent, widened on
  each side by 0.12 of the box's width and height and clipped to the image; the crop is resized to 28x28 and
  preprocessed exactly as the follow-up's arm F does, then area-resized to 14x14 for the students.
- **De-duplication, before any split.** Each image's 64-bit difference hash: the grayscale image resized to 9x8 by
  Pillow's Lanczos filter, one bit per horizontal neighbour pair (left brighter than right). Images whose hashes differ
  in at most 2 bits are linked, and linked images form groups (transitively). A group whose images all carry one label
  keeps its first image in sorted path order; a group whose images carry both labels is dropped whole. The counts are
  reported.
- **Split.** No patient identifier exists, so the split is by image: within each label, the kept images in sorted path
  order shuffled by `numpy.random.default_rng(0).permutation`, the first 80 percent (rounded down) for fitting and the
  rest for validation. Near-duplicates the hash misses may still cross the split, so the validation figure is internal
  only; the claims rest on the other sites.
- **External tests, never fitted on:** BUS-BRA (all 1,875 images) and BrEaST-Lesions-USG (all 256) cropped at the same
  margin exactly as the follow-up's arm F at $`m = 0.12`$ (BrEaST's four normal images scored whole); and BreastMNIST's
  official test split (156 whole frames), the published students' own ground, as a secondary figure.

## The models and the recipe

Each student's architecture as published: the CKKS student `small_medmnist_cnn(in_ch=1, n_classes=2, img_size=14,
channels=(4,), hidden=16)` (conv, ReLU, average pool, dense 196 to 16, ReLU, dense 16 to 2); the square student the
square-student trainer's `square_student()` (conv, batch norm, square, average pool, dense 196 to 2). Trained on BUSI's
ground-truth labels (there is no teacher for crops), by the published recipe otherwise: `train.train_torch` with
`TrainConfig(epochs=120, batch_size=32, lr=2e-3, patience=25, seed=s)`, cross-entropy weighted by the fitting part's
label counts, the epoch kept by validation AUC; seeds 0 to 4; on the CPU only (no GPU visible to the process). No
threshold is folded into the head for these measurements.

## What is measured

Per student and seed: the malignant-class AUC and AUPRC on BUSI's validation part, on BUS-BRA crops and on BrEaST
crops, the latter two with 95 percent intervals from 2,000 patient resamples (`numpy.random.default_rng(0)`), and the AUC
on BreastMNIST's test split; the published student's figures on the same crops, recomputed on the same inputs and held
to the follow-up's record; per student, the mean, minimum and maximum over seeds. The export seed is each student's best
by validation AUC (a tie goes to the lower seed); its weights in the page's `weights.json` form go through the page's
CKKS modules in node on every BrEaST crop, under the parameter sets the published student lists.

## Criteria, stated before any figure

For each student, a retrained version is recommended to the owner for publication only if all three hold:

1. its mean AUC over the five seeds on BUS-BRA crops is at least the published student's on the same crops plus 0.05;
2. the same on BrEaST crops;
3. its export seed's CKKS path meets the page's rule on every BrEaST crop under every listed parameter set: the largest
   logit difference at most $`10^{-3}`$, and no decision changed on a crop whose plaintext margin exceeds twice it.

The owner decides on publication after the results; nothing is published by this check. A failure is reported as
found.

## Not done here

No GPU, no teacher, no fine-tuning on BUS-BRA or BrEaST, no threshold moved on an external site, no augmentation
beyond the published recipe's (none), no axillary or overlay screening, and no image or per-image figure published.

## Compute

CPU. Script `scripts/check_busi_crop_students.py`, checkpoints in a work directory outside the repository; record
`docs/measurements/medical-busi-crop-students-<the run's date>.json`, aggregate figures only, with every archive's and
the published students' SHA-256.
