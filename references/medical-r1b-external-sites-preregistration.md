# Pre-registration: the teacher-guided client encoder with its encrypted square head (R1b) on two unseen sites

Written and committed on 2026-11-30, on the owner's choices of that day (freeze the draft as it stood, with the
lesion-crop arm as a description that decides nothing), and frozen at its SHA-256 in
`scripts/check_medical_r1b_external_sites.py` before any model below scores any image named here. CPU only; no
download: every file below is on this machine at the SHA-256 given.

## What is known, said first

- R1b (`medical_fl.encoder_square_head`, published 2026-11-30): a 4.7 MB client CNN trained, without any label, to
  reproduce the BreastMNIST teacher's 512 features on an unlabelled pool, with a square head on its 128-value output.
  On BreastMNIST's test split it scored a malignant-class AUC of 0.9091 (mean of 5 seeds) on the 104 images without a
  near-duplicate in training or validation, and the exported seed (seed 2) 0.9171 there and 0.9229 on all 156; the
  control square student 0.8393 and the teacher 0.9134 on the same 104
  (`docs/measurements/medical-encoder-head-second-2026-11-30.json`).
- Its unlabelled pool (`docs/measurements/breast-ultrasound-pool-2026-11-30.json`) held BUS-BRA's patients at even
  0-based positions of the sorted case numbers, and none of BUS-BRA's odd-position patients and none of
  BrEaST-Lesions-USG. So BUS-BRA's odd half is unseen patients of a site whose images the encoder has seen without
  labels, and BrEaST is a site it has never seen.
- On those sites, earlier and with other models: the published BreastMNIST models scored 0.59 to 0.66 on BUS-BRA's
  whole images and 0.49 to 0.63 on BrEaST's (`medical-busbra-external-2026-11-28.json`,
  `medical-breast-framing-normalisation-second-site-2026-11-28.json`); students retrained on BUSI's lesion crops
  scored 0.739 and 0.754 on BUS-BRA's crops and 0.648 and 0.690 on BrEaST's, and fell to 0.60 and 0.56 on whole images
  (`medical-busi-crop-students-2026-11-29.json`).

## The questions

1. Does R1b keep more of its BreastMNIST accuracy than the control square student on patients it has never seen, at a
   site whose unlabelled images shaped its encoder (BUS-BRA's odd half), and at a site it has never seen (BrEaST)?
2. Does its encrypted head agree with its plaintext head on these images, as the page requires?

## The data

- BUS-BRA: `data-full/raw/bus-bra/BUSBRA.zip` (SHA-256
  `ba3e6ed19cc37c682d8d39e25435bbf8a555a12cb7e641b5f2117685c95580ff`) and its `BUSBRA/bus_data.csv`. **Only the
  patients at odd 0-based positions of the sorted case numbers**, the complement of the pool's rule in
  `scripts/build_breast_ultrasound_pool.py`, every image of each. The label is `Pathology`: malignant is BreastMNIST's
  class 0, benign its class 1.
- BrEaST-Lesions-USG v1: the images-and-masks archive (SHA-256
  `c32e49cdfa54042e065582d0cb35978b5fc5e5b5e461b33bf773fb50cfdad355`) and the clinical sheet (SHA-256
  `89a8874496a6f1f93960390b963f7369b90f7e72ee08a738f2d17e37f5eff8bf`), all 256 images, read and labelled as the
  second-site pre-registration states (`Classification`: malignant is class 0, benign and normal class 1).
- **Whole images (the judged arm).** Each image read with Pillow's `convert("L")`, resized whole to 28 x 28 by the
  recipe of the BUS-BRA external test (scikit-image's cubic resize with anti-aliasing, rounded and clipped to 8 bits),
  then $`(x/255 - 0.5)/0.5`$, the encoder's input.
- **Lesion crops (described, deciding nothing).** Each image cropped to its lesion's box widened on each side by 0.12
  of the box's width (left and right) and height (top and bottom), clipped to the image, then treated as a whole image.
  BUS-BRA's box is its `BBOX`; BrEaST's is the extent of the image's tumour mask (pixels above 127 after
  `convert("L")`), and its normal images, which have none, are scored whole.
- **Leakage check, reported before any score.** Each whole image's Pearson $`r`$ at 28 x 28 against every image of the
  breast pool's cache (`data-full/artifacts/breast_us_pool/pool_breast_28.npz`, SHA-256
  `a5cf51f6f4f91fb11c2c3165d6bb7980567f21fe36535ed2394550798a8d15c6`). Any image at 0.98 or more is listed, and every
  figure is given with and without those images; the judged figure is the one with them.

## The models

- **R1b, exported seed 2:** the published `onnx/encoder.onnx` (SHA-256
  `31964cf7c8e96f1d293ea143a1d2154374e2bd8d4462a22a9ed4d94f8fb5103b`, equal to the work directory's
  `r1_e1_seed2.onnx`) and `weights.json` at the SHA-256 `models/hub_file_hashes.json` pins, or nothing runs.
- **R1b's other four seeds** (reported as the mean and range over all five, not judged), from the second run's work
  directory: `r1_e1_seed1.onnx` `5b1c2ac3...63c5`, `r1_e1_seed3.onnx` `06082df3...f95d`, `r1_e1_seed4.onnx`
  `6be882ed...83bf`, `r1_e1_seed5.onnx` `0e326818...b16a`, with `r1b_head_seed{1,3,4,5}.json` (`c0b7c767...d49c`,
  `bf04c644...851b`, `c5e6afa8...537c`, `fb3a8122...1f7e`); the script holds the full SHA-256s.
- **The control:** the second run's refitted square student, its exported seed 2 (`control_seed2/model.safetensors`,
  SHA-256 `4cd73facb473182a052e0f5c9ab4e7d4bbdf0bf1212501434911fa28f875af82`), scored as that run scored it.
- **Beside them, reported:** the page's published square student and the teacher's published ResNet-18 fp32 graph, at
  their pinned SHA-256s.

## What is measured

Per site, arm and model: the malignant-class AUC and AUPRC from the model's own score, each with a 95 percent interval
from 2,000 patient resamples (`numpy.random.default_rng(0)`), and the accuracy and the confusion matrix at the model's
own rule (the head's argmax, a tie read as class 0). For R1b's exported seed against the control's on the same images,
the paired DeLong test (Sun and Xu's midranks, `qsh.models.metrics.delong_paired`), one-sided, R1b greater.

CKKS: R1b's head on each site's whole-image latents under A2 and B through the page's own module in node, 30 runs per
set and site: the largest logit error, and any decision changed on an image whose plaintext margin exceeds twice it.

## Stated before any figure

- **Criterion E1, per site** (whole images; the claim "R1b carries to this site better than the control"): the
  one-sided paired DeLong $`p`$ below 0.05 after Holm's step-down over the two sites. If it is not met at a site, the
  page says nothing about R1b at that site beyond the figures, and nothing is retrained.
- **Criterion E2** (the page's rule): on every image of both sites and under both sets, the largest logit error at most
  $`10^{-3}`$, and no decision changed on an image whose plaintext margin exceeds twice it.
- Expected: lower AUCs than on BreastMNIST at both sites; BUS-BRA's odd half above BrEaST for R1b [inference: its
  encoder saw BUS-BRA's images without labels]. Not predicted: whether R1b beats the control at either site, and the
  crops' direction.
- Nothing on the page or the Hub changes because of a result. Whether a card shows these figures, and whether the
  encoder's card names a site where E1 holds, is the owner's choice after them.

## Not done here

No retraining, no adaptation to the new sites, no new download, no GPU.

## Compute

CPU. The record is `docs/measurements/medical-r1b-external-sites-2026-11-30.json`.
