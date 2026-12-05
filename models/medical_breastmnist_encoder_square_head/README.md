---
license: other
license_name: cc-by-4.0-asserted-by-medmnist
license_link: https://creativecommons.org/licenses/by/4.0/
library_name: onnx
pipeline_tag: image-classification
tags:
  - quantum-safe
  - privacy-preserving
  - medical-fl
  - onnx
  - onnxruntime-web
---

# Teacher-guided BreastMNIST client encoder with an encrypted square head

encoder in the clear: six 3x3 convolutions (64, 128, 256 channels, batch norm, ReLU), global average pool, dense to 128; head under CKKS: standardise, dense 128->16, x^2, dense 16->2; 28x28 input

Part of [QSMPC-QKD-QHE-AI-Hybrid](https://github.com/Quantum-Daemons/QSMPC-QKD-QHE-AI-Hybrid),
a quantum-safe orchestration demo.
This is a **split** model for the `medical_fl` use case: a small CNN encoder the client runs in the
clear on its own image (`onnx/encoder.onnx`), and a square head (`weights.json`) that the page evaluates
under CKKS on the encoder's 128 encrypted latents. `onnx/model.onnx` is the two joined, in plaintext, for
re-scoring. The encoder is teacher-guided: fitted by function matching to the pooled features of the page's
ResNet-18, and the head trained on the teacher's soft labels, so this carries the teacher's representation
in a smaller network. Its weights are public, so a client can also reach the same decision in the clear.

## Measured performance

| metric | value |
|---|---|
| `agreement` | 0.948718 |
| `auc` | 0.922932 |
| `auc_judging` | 0.917075 |
| `disagreement_on_positives` | 0.095238 |
| `export_seed` | 2 |
| `majority_class_rate` | 0.730769 |
| `n_classes_predicted` | 2 |
| `n_eval` | 156 |
| `student_metric` | 0.865385 |
| `student_params` | 1179250 |
| `teacher_metric` | 0.865385 |
| `teacher_params` | 11171266 |

## Published baselines this is measured against

- **Target metric**: AUC
- **Baseline to beat**: 0.901 - ResNet-18 @28px, MedMNIST v2, Yang et al., Scientific Data 10:41 (2023) (AUC 0.901 / ACC 0.863)
- **Published ceiling**: 0.919 - Google AutoML Vision, MedMNIST v2 (AUC 0.919)

## Training data

- **Dataset**: MedMNIST v2 BreastMNIST
- **Licence**: CC-BY-4.0 asserted by MedMNIST; the BUSI authors publish no licence
- **Source**: https://medmnist.com/ (licence read 2026-10-26)
- **Attribution (CC-BY-4.0 asserted by MedMNIST; the BUSI authors publish no licence)**: Yang, Shi, Wei, Liu, Zhao, Ke, Pfister & Ni, 'MedMNIST v2 - A large-scale lightweight benchmark for 2D and 3D biomedical image classification', Scientific Data 10:41 (2023), and Yang, Shi & Ni, 'MedMNIST Classification Decathlon: A Lightweight AutoML Benchmark for Medical Image Analysis', IEEE ISBI 2021; CC BY 4.0. BreastMNIST is derived from Al-Dhabyani, Gomaa, Khaled & Fahmy, 'Dataset of breast ultrasound images', Data in Brief 28:104863 (2020).

780 images at 28x28, MedMNIST's smallest size; also the corpus of this project's three encrypted BreastMNIST models. TWO problems, both upstream of MedMNIST, both checked 2026-08-10. LICENCE: MedMNIST licenses ITSELF CC BY 4.0, but BreastMNIST is a resize of BUSI (Al-Dhabyani et al., Data in Brief 28:104863, 2020) and the CC BY there attaches to the ARTICLE - PMC carries 'This is an open access article under the CC BY license' and states no separate licence for the data, while the dataset host (scholar.cu.edu.eg) asks only 'If you use this dataset, please cite'. A citation request is not a grant. CHECKED AGAIN 2026-10-26 at every source the authors publish: the host page asks the same in every capture from 2021 to 2026; the article's supplements hold the Baheya Hospital ethics committee's approval to publish the dataset publicly and the waiver of consent, and no licence; the authors made no repository deposit; and every Kaggle mirror carries a licence its uploader chose, none of them an author. So the BUSI authors publish no licence: the data was released publicly with no terms, and the only licence anyone states is MedMNIST's CC BY 4.0 for its derived dataset. The five Hub repos trained on it stay public on that basis, by decision (2026-10-26). That differs from CIC-IDS2017, declined, and ImageNet, dropped: their providers state conflicting or restrictive terms, and BUSI's state none. CONTAMINATION: Pawlowska, Karwat & Zolek (Letter to the Editor, Data in Brief 48:109247, 2023-05-19; PMC10293973, read 2026-10-31) report that 155 images are copies of other images in the collection, 19% of its 780 (the duplicated cases their Appendix B lists come to 235 items), that eight lesion images appear in both the benign and the malignant sets, and that 70 images, more than 8%, 'show other structures than the breast' (their Table B3 lists them as suspected axilla images); they warn of train/test leakage. MEASURED HERE on the actual npz rather than assumed: at 28x28 exactly ONE pair survives as a pixel-exact duplicate - train[115] label=0 (MALIGNANT) and test[76] label=1 (BENIGN). The same image, trained as malignant and scored as benign. That is 1 of 156 test images, 0.64%, which the model cannot get right and which no amount of training fixes. Loosening to RMSE<=0.05 finds 216 near-duplicate pairs, 120 crossing a split boundary and 6 both crossing AND contradicting. Measured again on 2026-11-30 by Pearson correlation (docs/measurements/breastmnist-near-duplicates-2026-11-30.json): 52 of the 156 test images have a near-duplicate at r >= 0.98 among the training and validation images (48 among the training images alone), and 145 of the 546 training images have another; without those 52 the two published models measured there move by at most 0.0021 in AUC.

### Further training data, without labels

The encoder was fitted to the teacher's pooled features on these images as well as BreastMNIST's 546 training
images; no label of theirs was read. Each image was converted to grey levels and resized whole to 28 x 28 (the
changes made), and any of these images within Pearson r = 0.98 of a BreastMNIST validation or test image would
have been removed (none was). BreastMNIST's own training images stayed, though 48 of its test images have a
near-duplicate among them. None of their images is in this repository.

- **BUS-UCLM** v3 (Vallez, Bueno, Deniz, Rienda and Pastor; Mendeley Data, 2025, doi:10.17632/7fvgj4jsp7.3),
  CC BY 4.0; its 37 Doppler images left out.
- **BUSI_WHU** v3 (Huang, Zhang, Zhang, Li, Ma, Deng, Shen, Wang, Mei and Lei; Mendeley Data, 2025,
  doi:10.17632/k6cpmwybk3.3), CC BY 4.0.
- **Breast Ultrasound Image** v1 (Rodrigues; Mendeley Data, 2017, doi:10.17632/wmy84gzngw.1), CC BY 4.0.
- **BUS-BRA** (Gomez-Flores, Gregorio-Calas and Coelho de Albuquerque Pereira, 'BUS-BRA: A Breast Ultrasound Dataset
  for Assessing Computer-aided Diagnosis Systems', Medical Physics, 2024; Zenodo 8231412), CC BY 4.0 on its record
  and a permissive licence in its archive that asks this citation; the patients at even positions of the sorted
  case numbers only.

Licences: https://creativecommons.org/licenses/by/4.0/

## Notes and limitations

Split inference: the client runs the encoder in the clear on its own image and encrypts the 128 latents; the square head runs on the ciphertexts under CKKS (N=8192 with 48+34+34+34+52 bits, A2, or N=16384 with 60+40+40+40+60, B, both within the HomomorphicEncryption.org standard's 128-bit post-quantum bound and the classical estimates of Bossuat et al.'s 2025 guidelines, IACR CiC 1(4), Table 5.2), and the client decrypts two logits. The encoder is teacher-guided: fitted to the pooled features of this page's ResNet-18 (medical_fl.resnet18) by function matching on unlabelled breast ultrasound (BreastMNIST's training images, BUS-UCLM, BUSI_WHU, Rodrigues 2017 and half of BUS-BRA's patients; the last four CC BY 4.0, BreastMNIST under the CC BY 4.0 MedMNIST asserts), and the head on the teacher's soft labels, so this is the teacher's representation in a 1.2 M-parameter network. Pre-registered (R1b of references/medical-encoder-head-second-preregistration.md), judged on the 104 test images without a near-duplicate: test AUC 0.9091 over five seeds against 0.8393 for the refitted fully encrypted square student and 0.9134 for the teacher, and a one-sided paired DeLong test of the exported seeds (0.9171 against 0.8219 on those 104) survives Holm's correction over four arms; the exported seed, chosen by validation AUC, scores 0.9229 on all 156, where the five seeds average 0.9106, below the published ceiling of 0.919 (Google AutoML Vision in MedMNIST v2). Under CKKS over 30 runs per parameter set on all 156 images the decrypted logits are within 3.3e-6 (A2) and 1.2e-7 (B) of the plaintext ones, with no decision changed. On two other sites, pre-registered (references/medical-r1b-external-sites-preregistration.md) and judged on whole images: on 935 images of BUS-BRA's patients outside the unlabelled pool, a site whose other patients' images the encoder had seen without labels, AUC 0.633 against 0.578 for the fully encrypted square student (one-sided paired DeLong p = 0.0024, Holm's correction over the two sites); on BrEaST-Lesions-USG's 256 images, a site it never saw, 0.514 against 0.629, not better. Its BreastMNIST AUC does not carry to a site it never saw, nor fully to BUS-BRA. Its weights are public, so a client can also reach the same decision in the clear. MedMNIST states that its dataset is NOT intended for clinical use, and neither is this model.

## Honest scope

This model is published as part of a research proof of concept, not as a production system.
Numbers above are what this repository measured on the split described, with the code in
`scripts/train/`. Where a figure is carried from the literature rather than measured here,
it is labelled as such.
