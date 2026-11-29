# Pre-registration: a client-side encoder and an encrypted square head for the medical page's BreastMNIST students

Written on 2026-11-29 as a draft for the owner's reading, on the owner's choice of that day ("a new pre-registration on
data with more room to improve"), and committed on 2026-11-30 on the owner's choice of that day (the square head as
written, the GPU approved), unchanged but for this paragraph, the title and the paragraph after the criteria that
begins "Before the page keeps its students", which the owner asked for. It is frozen at its SHA-256 in its script
before any model below is fitted. Nothing here changes a page.

## What is already known, said first

- The medical page runs two encrypted BreastMNIST students (MedMNIST v2, CC BY 4.0; 546 train, 78 validation, 156
  test images, 42 malignant in test): `medical_fl.student` (3,226 parameters, 14 x 14, test AUC 0.788, ReLU and
  pooling in the clear between its CKKS layers) and `medical_fl.square_student` (434 parameters, end to end under CKKS
  at depth 3, test AUC 0.820, references/medical-square-student-preregistration.md). Their teacher, `medical_fl.resnet18`
  (trained from random initialisation, no ImageNet weights), scores 0.915. The gap to the teacher is about 0.09 to 0.13
  of AUC, against one standard error near 0.044 for this test split (Hanley and McNeil, 1982).
- `docs/deliverable-verification.md` has held an open trigger since Round 34: *a latent-space encoder whose latent
  fits 4096 CKKS slots at multiplicative depth 1 and runs under onnxruntime-web*, after Kim et al. (arXiv:2506.15258),
  who encode chest X-rays with a VQGAN latent and classify the latent under HE. The record says the transfer to a
  28 x 28 input is the open measurement.
- On other sites every BreastMNIST model falls (BUS-BRA AUC 0.59 to 0.66, BrEaST 0.49 to 0.63). Nothing here addresses
  that, and nothing here may be read as a cross-site result.

## The question

Does an encoder that the client runs in the clear, trained without labels, with a square head that runs under CKKS,
come closer to the teacher than the page's fully encrypted square student, at a cost the page carries?

## The arms

- **Control:** the page's square student's architecture and recipe (its pre-registration), seeds 1 to 5, refitted and
  checked against its record before anything else is trained (the exported seed's test AUC to within 1e-6, or stop).
- **Candidate:** an encoder trained on the 546 training images alone, without labels (a small convolutional autoencoder
  at 28 x 28 with a latent of 64 values; mean squared reconstruction error, Adam at $`10^{-3}`$, at most 200 epochs, the
  epoch by validation reconstruction error), exported to ONNX for onnxruntime-web; then a head on the standardised
  latent, 64 inputs, a dense layer to 16 units, $`x^2`$, a dense layer to 2 outputs, trained on the teacher's labels by
  the control's recipe; seeds 1 to 5 for the head, one encoder (seed 0).
- **Reference, never for the page:** the same head on the teacher's own penultimate features (512 values), which shows
  what the teacher's representation allows; it is reported and not adopted, since a client that runs the teacher's
  layers already holds the teacher's decision.

## The criteria

1. **Closer to the teacher.** The candidate's mean test AUC over seeds 1 to 5 is at least the control's mean plus 0.044
   (one standard error; a margin chosen now, before any figure).
2. **No collapse.** Every candidate seed scores a test AUC of at least 0.60 and predicts both classes.
3. **The trigger's condition.** The latent fits 4,096 CKKS slots. The trigger names depth 1 (a linear head on the
   latent); this draft's head is the page's square module at depth 3 (dense, square, dense), which A2 and B already
   cover. For the owner to choose before freezing: the square head as written, or the trigger's literal linear head
   (then the page's linear CKKS path, depth 1), not both.
4. **Fidelity under CKKS, from run to run.** The exported seed on the 156 test images, by the page's square module, 30
   runs a set with fresh keys: the largest logit error at most $`10^{-3}`$, and no decision changed where the two
   logits differ by more than twice it.
5. **Fit for the page.** In a fresh Web Worker in headless Chrome, the encoder under onnxruntime-web (WASM) and the head
   under the page's set take at most 30 s for the 156 images in each of three runs, and the worker's memory stays at
   most 1.5 GB.

If 1 or 2 fails, the page keeps its students and the record says why; if 4 or 5 fails under one set only, that set is
not offered. Whatever the outcome, the record gives every seed's test and validation AUC for every arm.

Before the page keeps its students on a failure of 1 or 2 (the owner's instruction of 2026-11-30, a policy of not
falling back without looking for a fix first): the record's reasons are followed by a search of the 2026 literature
and practice for methods that address the failure found (for example a different self-supervised objective, a
larger or differently shaped latent, a head distilled from the teacher's probabilities), each read at its source, and
a proposal to the owner. Nothing fitted under this pre-registration is changed after its figures are seen; a method
the owner chooses is pre-registered anew.

## Not done here

No ImageNet or other pretrained weights (licence and the teacher's own no-ImageNet rule); no change to the teacher; no
other dataset; no cross-site figure; the encoder is not tuned on labels.

## Compute

The encoder and the heads on the GPU (minutes), on the owner's approval of that job; CKKS and the worker on the CPU.
Record `docs/measurements/medical-encoder-head-<the run's date>.json`.
