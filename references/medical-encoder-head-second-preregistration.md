# Pre-registration: four client encoders for the medical page's encrypted BreastMNIST head, judged on the test images without a near-duplicate

Written on 2026-11-30 as a draft for the owner's reading, on the owner's choices of that day (panel): four judged
arms (R1a, R1b, R2, R3), the downloads of MedMNIST+ BreastMNIST at 64 px, BUSI_WHU v3, Rodrigues 2017 and six
general-ultrasound sets, R1a allowed on the page if it passes and the page says what it is, and judging on the test
images without a near-duplicate. Committed on 2026-11-30 on the owner's choice of that day (read; criterion 1(b)
judged; the GPU approved), unchanged but for this paragraph and the line after the outcomes, which now records that
choice. It is frozen at its SHA-256 in its script before any model below is fitted. Nothing here changes a page.

## What is already known, said first

- **The first pre-registration** (`references/medical-encoder-head-preregistration.md`,
  `docs/measurements/medical-encoder-head-2026-11-30.json`) failed its criterion 1. An unlabelled autoencoder's 64-value
  latent with the square head scored a mean test AUC of 0.8326 over five head seeds, on all 156 test images. The page's
  square student, refitted, scored 0.8435, and the threshold was 0.8875. The same head on the teacher's 512 pooled
  features scored 0.9005, so the representation, not the head or CKKS, falls short. Only one encoder seed was run.
- **Near-duplicates and the judging set.** 52 of the 156 test images have a training or validation image at Pearson
  $`r \ge 0.98`$ at 28 x 28, 6 of them malignant (`docs/measurements/breastmnist-near-duplicates-2026-11-30.json`). On
  the 104 left (36 malignant), the teacher scores 0.9134 and the page's square student (exported seed 2) 0.8219.
- **The two searches of 2026-11-30**, read at source (`references/medical-encoder-head-improvements-2026-11.md`):
  - Pixel reconstruction is the wrong objective for frozen features.
  - A tiny network learns far more from a teacher than from its own self-supervised objective (TinySSL: SimCLR 44.45,
    distillation 61.71 to 62.70, labels 66.68).
  - Reusing the teacher's classifier on aligned student features is the strongest feature distillation in CVPR 2024's
    table (SimKD).
  - A teacher whose outputs are fixed overfits a small dataset; consistent views with mixup do not (Beyer et al.).
  - On ultrasound, self-supervised methods have lost to labels-only training (Huang et al., CVPR 2024: SimCLR -7.8).
  - Label-free learning on BreastMNIST alone reaches 0.856 with SimCLR and a ResNet-50 at 64 px (Bundele et al.).
- **The pools, from the EDA record** (`docs/measurements/breast-ultrasound-pool-2026-11-30.json`, committed before the
  freeze). The breast pool holds 3,309 images:
  - BreastMNIST's 546 training images;
  - BUS-UCLM's 646 (37 Doppler images left out; 38 patients);
  - BUSI_WHU's 927;
  - Rodrigues 2017's 250, small images (median 139 x 93 pixels) that look like lesion crops;
  - BUS-BRA's 940 images of the 532 patients at even positions (532 patients and 935 images held out).

  No pool image is within $`r = 0.98`$ of a BreastMNIST validation or test image; the largest is 0.943 (BUS-BRA). The
  general pool holds 22,130: FETAL_PLANES_DB 12,400, HC18 1,334, PSFHS 1,358, the African fetal planes set 450,
  TN5000 5,000 and FASS 1,588, their masks and annotations left out, none within 0.98 either.
- **The page's cost, measured with random weights before the freeze** (no training, no label). The 156 test images,
  in a fresh worker on one thread:

  | Encoder and head | Time | Memory |
  |---|---|---|
  | E2 at 64 x 64, 512-value square head, A2 | 13.1 s | 0.31 GB |
  | E2 at 64 x 64, 512-value square head, B | 25.8 s | 0.65 GB |
  | E1 at 28 x 28, linear head on the page's linear path | 1.6 s | 0.06 GB |

  So R2 runs at 64 x 64. Its float32 graph is 44.7 MB, and B leaves little room under 30 s on a slower machine.
- **The power of the paired test [inference].** With 36 malignant images, a one-sided paired DeLong test reaches
  Holm's first level (0.0125) only for a difference near 0.08, if the two models' AUC estimates correlate at about 0.6.
  That is close to the teacher's own lead over the control on this set (0.9134 against 0.8219). Criterion 1 as
  written is therefore strict; see the decision below.

## The question

Can a client-side encoder, run in the clear under onnxruntime-web, with a head under CKKS, come closer to the teacher
than the page's fully encrypted square student, at a cost the page carries? Four routes are judged:
- two teacher-guided (R1a, R1b);
- two label-free (R2, R3).

## Data

- **BreastMNIST** (MedMNIST v2, CC BY 4.0, from BUSI), at 28 x 28: `breastmnist.npz`, MD5 750601b1...; the official
  splits. **At 64 x 64** (MedMNIST+, Zenodo 10519652 v3.0): `breastmnist_64.npz`, MD5 742edef2..., the same splits and
  indices.
- **The judging set** is the 104 test images of the near-duplicate record. The 52 others are never used for judging;
  every arm's AUC on all 156 is reported beside it.
- **The unlabelled breast pool** (no label is read):
  - BreastMNIST's 546 training images;
  - BUS-UCLM v3 (Mendeley 7fvgj4jsp7, CC BY 4.0), with Doppler images excluded;
  - BUSI_WHU v3 (Mendeley k6cpmwybk3, CC BY 4.0);
  - Rodrigues 2017 (Mendeley wmy84gzngw, CC BY 4.0);
  - the patients of BUS-BRA (Zenodo, CC BY 4.0) at even positions in the sorted list of patient IDs.

  BUS-BRA's odd-position patients and all of BrEaST-Lesions-USG stay unseen.
- **Whole images**, converted to grey levels and resized to 28 x 28 and 64 x 64 by the recipe of the BUS-BRA external
  test (scikit-image's cubic resize with anti-aliasing, rounded to 8 bits).
- **Deduplication before any fit.** Any pool image at $`r \ge 0.98`$ (28 x 28) to a BreastMNIST validation or test
  image is removed. The counts per source are recorded in the EDA record
  (`docs/measurements/breast-ultrasound-pool-2026-11-30.json`), which is committed before the freeze.
- **The general-ultrasound pool** (the reported arm R2g only), all CC BY 4.0: FETAL_PLANES_DB, HC18, PSFHS, the
  African fetal planes set, TN5000 and FASS, prepared the same way.
- **Checksums.** Every file's checksum is the one its repository's API gives (Zenodo MD5, figshare MD5, Mendeley
  SHA-256), as in each folder's `MANIFEST.json`.

## The control

The page's square student's architecture and recipe (`references/medical-square-student-preregistration.md`), refitted
for seeds 1 to 5, checked against its record first: the exported seed's test AUC on all 156 must be within 1e-6 of
0.819758, or the script stops. The record was made on this machine's GPU, and only that reproduces it: a code test on
the CPU gave 0.829156 for the same seed.
- Its mean test AUC on the judging set is $`C`$.
- The margin $`m`$ is one Hanley and McNeil (1982) standard error at $`A = C`$, with the 36 malignant images as the
  abnormal group and the 68 others as normal:
  - $`m^2 = [A(1-A) + 35(Q_1 - A^2) + 67(Q_2 - A^2)] / (36 \cdot 68)`$
  - $`Q_1 = A/(2-A)`$ and $`Q_2 = 2A^2/(1+A)`$.
- Both are computed and written to the record after the control's refit and before any arm is fitted.

## The arms

Every learned encoder runs five seeds (1 to 5); each seed has its own head, fitted with the same seed. An arm's exported
seed is the seed with the best validation AUC against the truth labels, the smaller seed on a tie.

### R1: the teacher's features distilled into a small client CNN (R1a and R1b share the encoders)

- **Student E1** (about 1.2 M parameters, 28 x 28 input):
  - three stages of two 3 x 3 convolutions, with 64, 128 and 256 channels;
  - stride 2 at the start of stages 2 and 3;
  - batch normalisation after each convolution (inference statistics in the exported graph) and ReLU;
  - global average pooling and a dense layer to a 128-value latent $`z`$.
- **Teacher.** The page's ResNet-18 (`models/medical_breastmnist_resnet18`, its PyTorch checkpoint), in eval mode. Its
  512 pooled features must match the ONNX graph's to 1e-4 on the 546 training images, or the script stops.
- **Objective: function matching** (Beyer et al., CVPR 2022).
  - Every step, one augmented view, mixed with a permutation of the batch at $`\lambda \sim U(0, 1)`$, goes to both
    networks.
  - The loss is the mean squared error between $`P z`$ and the teacher's standardised pooled features $`\tilde f`$ of
    that same view. $`P`$ is a training-only dense layer from 128 to 512; the mean and deviation come from the teacher
    on the 546 unaugmented training images.
  - No cross-entropy (Cooper et al., 2025).
- **Augmentation (28 x 28):**
  - random resized crop, area 0.6 to 1, aspect 0.8 to 1.25;
  - rotation within 12 degrees;
  - horizontal flip at 0.5;
  - brightness and contrast within 0.15, gamma 0.85 to 1.15.
  - No vertical flip (it lost on average in Tupper and Gagne, TMLR 2025), and no colour.
- **Data:** the breast pool, the transfer set.
- **Optimisation:**
  - AdamW, learning rate $`2 \times 10^{-3}`$ and weight decay $`5 \times 10^{-4}`$, cosine to 0 after 50 warm-up
    epochs;
  - batch 256, 3,000 epochs.
  - Every 25 epochs the validation feature loss is measured: the same loss on BreastMNIST's 78 unaugmented validation
    images, no label read. The epoch kept has the lowest loss, the earliest on a tie.
- **R1a head (no training):** the teacher's own classifier composed with $`P`$ and the standardisation, which is one
  affine map $`z \mapsto A z + c`$ from 128 values to 2 logits. It runs on the page's linear CKKS path
  (`encryptedLinearBatch`; $`N = 8192`$, moduli 60, 40, 40, 60 bits, scale $`2^{40}`$), at depth 1.
- **R1b head:** the square head on $`z`$ standardised by the training latents (128 to 16, $`x^2`$, 16 to 2), trained
  on the teacher's soft labels:
  - KL divergence at temperature 4, times 16;
  - fresh augmented views of the 546 training images through the frozen encoder each epoch;
  - Adam at $`2 \times 10^{-3}`$, batch 32, at most 120 epochs, patience 25 on the validation AUC against the truth
    labels.
- **R1a on the page:** if it is adopted, the page and the model card call it a teacher-guided encoder whose head is
  the teacher's classifier, and say that its public weights let a client compute the same decision in the clear, as
  with the page's students (the owner's choice of 2026-11-30).

### R2: a label-free encoder on the breast pool (SimCLR, 64 x 64)

- **Encoder E2:**
  - ResNet-18 in torchvision's layout with a one-channel 7 x 7 stride-2 stem and max pooling, at 64 x 64;
  - 512 pooled values, about 11.2 M parameters;
  - its float32 ONNX graph at most 50 MB.
- **Objective:**
  - NT-Xent at temperature 0.2;
  - two views an image, batch 512;
  - a training-only projection MLP (512, 512, 128).
- **Augmentation (64 x 64):**
  - random resized crop, area 0.35 to 1;
  - rotation within 15 degrees;
  - horizontal flip at 0.5;
  - brightness, contrast and gamma as in R1;
  - Gaussian blur of at most 1 pixel;
  - multiplicative speckle (gamma-distributed, standard deviation 0.1).
  - No vertical flip, colour or solarisation (Mine-JEPA, 2026: natural-image augmentations made from-scratch
    self-supervision worse than none).
- **Optimisation:**
  - AdamW, learning rate $`2 \times 10^{-3}`$ and weight decay $`10^{-4}`$, cosine after 10 warm-up epochs;
  - 800 epochs.
- **Selection without labels:**
  - every 25 epochs, RankMe (Garrido et al., ICML 2023), the effective rank of the 78 validation images'
    representations;
  - the epoch kept has the highest RankMe, the earliest on a tie.
- **Head:** the square head on the 512 standardised values (512 to 16, $`x^2`$, 16 to 2), trained as in R1b.

### R3: R2 distilled without labels into the small client CNN (28 x 28)

- **Teacher:** R2's exported seed, frozen: its saved PyTorch state, held to its ONNX graph (1e-3) before use.
- **Student:** E1 as in R1.
- **Views:** every step, one augmented view per pool image at 64 x 64 goes to the teacher, and the same view
  area-downsampled to 28 x 28 to the student.
- **Loss:** $`1 - \cos(P_3 z, \tilde g)`$, where $`\tilde g`$ is R2's standardised pooled features and $`P_3`$ a
  training-only dense layer from 128 to 512.
- **Augmentation, optimisation and selection:** as in R1, without mixup, for 1,000 epochs.
- **Head:** as in R1b.

### R2g, reported and never judged

R2 on the breast pool and the general-ultrasound pool together, for 200 epochs.

## The criteria, for each judged arm

1. **Closer to the teacher.**
   - (a) The arm's mean test AUC on the judging set over its five seeds is at least $`C + m`$.
   - (b) A one-sided paired DeLong test (DeLong et al., 1988; Sun and Xu, 2014) of the arm's exported seed against the
     control's exported seed (2) on the judging set is rejected by Holm's procedure at a family-wise 0.05 over the four
     judged arms.
   - Criterion 1 holds when (a) and (b) both do.
2. **No collapse.** Every seed scores at least 0.60 on the judging set and predicts both classes. For R2 and R3, the
   RankMe of the encoder's validation representations is at least 4.
3. **The trigger's condition.** The latent fits 4,096 CKKS slots (128 values for E1, 512 for E2).
4. **Fidelity under CKKS, from run to run.** The exported seed on the 156 test images, 30 runs a set with fresh keys:
   the largest logit error is at most $`10^{-3}`$, and no decision changes where the two logits differ by more than
   twice it.
   - For the square heads: the page's square module under A2 and B.
   - For R1a: the linear path's set above.
5. **Fit for the page.** In a fresh Web Worker in headless Chrome, with onnxruntime-web (WASM) on one thread, the
   encoder and the head under the page's set must, for the 156 test images in each of three runs:
   - take at most 30 s;
   - keep the worker's memory at most 1.5 GB.

   The encoder's ONNX file is at most 50 MB.

**Outcomes.**
- **Several arms pass.** If several arms pass 1 to 5, the page takes the one with the highest mean validation AUC
  over its seeds; on a tie, the one with fewer encoder parameters. The others are reported.
- **Criterion 1 or 2 fails for all.** If 1 or 2 fails for every judged arm, the record says why. By the owner's
  standing instruction of 2026-11-30, the page does not keep its students before a further search for a fix and a
  proposal to the owner.
- **Criterion 4 or 5 fails for one set only.** That set is not offered.
- **Always reported, whatever the outcome:**
  - every seed's validation AUC, and its test AUC on the judging set and on all 156, for every arm and the control;
  - the paired DeLong p-values, raw and Holm-adjusted;
  - the teacher's mean maximum probability and entropy on the training, validation and augmented views;
  - each arm's agreement with the teacher's decisions.

**The owner's choice before freezing (2026-11-30):** criterion 1(b), the paired test under Holm, is part of the
judgement (strict; see the power note above).

## Not done here

- No ImageNet or other pretrained weights, and no change to the teacher.
- No label of any pool image is read.
- BUSI and any set that holds BUSI images are excluded, apart from BreastMNIST itself, by the decision of 2026-10-26
  (`DATA_LICENSES.md`).
- No BrEaST or held-out BUS-BRA figure is judged. They may be reported later under their own pre-registration.

## Compute

Order:
1. Before the freeze, done: the EDA record and the pool caches, and the timing of random encoders (above), on the CPU;
   and a code test of every stage on the CPU with two epochs and two seeds, whose figures mean nothing and were not
   read.
2. The control's refit, on the GPU (seconds).
3. R1, R2, R3 and R2g, on the GPU on the owner's approval of the job. About 3 to 6 hours in all [inference].
4. CKKS and the worker, on the CPU, on a quiet machine.

Record: `docs/measurements/medical-encoder-head-second-<the run's date>.json`.
