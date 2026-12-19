# Pre-registration: D1 v2, per-haplotype 3D-genome divergence from AkitaV2 (genomics page, 2026-12-13)

Frozen and committed after the GPU check below passed and before any map of any haplotype is computed. It finalises the
draft of 2026-11-26 (outside the repository) with the owner's choices of 2026-11-26 (panels 7 and 8), 2026-11-27 and
2026-12-12, and with the clarifications listed at the end, each written before any label existed. What is known when
freezing: D1 v1's record (`references/genomics-3d-divergence-preregistration.md` and
`docs/measurements/genomics-3d-divergence-2026-11-26.json`: 4 of 12 windows reached the criterion, 6 were needed), the
inputs' counts (single-nucleotide variants a window) and the port checks. Nothing here is changed after a label is
seen; a change is an addendum with its date and reason.

## What it is and is not

The target is a **prediction**, not a measurement: AkitaV2 (Smaruj, Kamulegeya, Kelley and Fudenberg, PLoS Comput Biol
21(2), e1012824, 2025; CC BY) predicts a chromatin contact map for a 1 Mb window from its sequence. D1 v2 runs it on each
1000 Genomes haplotype and on the GRCh38 reference, so the labels and the inputs come from one genotype source (D1 v1's
did not: its carriers came from Ensembl's 2017 lift-over, its teacher from the 2019 re-call). Nothing here is a disease
risk, a clinical figure or a measurement of anyone's chromatin, and the page would say so.

The weights: David Kelley (Calico) answered the owner's inquiry on 2026-12-12 that the trained Akita v1 and AkitaV2
weights are under the basenji repository's Apache-2.0, commercial use and the publication of derived predictions and
results included. The weights are not redistributed. **Nothing AkitaV2-derived is published before 2026-12-19** (the
owner's choice of 2026-12-12, a week for the second author's view).

## Inputs

- **Model.** The AkitaV2 human head (`model0_best.h5`, 12,854,344 bytes a fold, each checked against the bucket's MD5),
  target index 0 (HFF Micro-C, Krietenstein et al. 2019; `3-2021/data/hg38/targets.txt`), run in PyTorch by
  `scripts/train/akita_v2_d1v2.py` from the port check's graph.
- **Fold.** Each window is scored by the model whose held-out test fold holds it (AkitaV2's README: a model's index is
  its test fold, index plus one modulo eight its validation fold), from the bucket's `sequences.bed`: windows 1 to 11
  each overlap sequences of exactly one fold (folds 4, 6, 7, 0, 6, 2, 2, 4, 3, 4, 4). **Window 0** (chr19) overlaps no
  sequence of any fold, so no model was trained on it; it is scored by fold 0's model.
- **Input.** The 1,310,720 bp centred on each of D1 v1's twelve windows (kept for continuity, the owner's choice), so
  after the model's crop the 512 by 512 map of 2,048 bp bins covers exactly the window's 1,048,576 bp. GRCh38 from
  Ensembl REST.
- **Genotypes.** The 1000 Genomes 20190312 biallelic SNV and INDEL release (GRCh38, phased), range reads through its
  tabix index. Single-nucleotide variants only, whose reference allele matches GRCh38 at the position; every call must
  be phased and biallelic, or the stage stops.
- **Individuals and split.** D1 v1's 2,457 individuals and its split by individual (1,719 fit, 369 validation, 369
  test, the test set holding the 30 the genomics payload ships); both haplotypes of a person in the same part.
- **Ancestor.** The inferred human-archaic ancestor in hg38 coordinates (`human_archaic_ancestor_in_hg38_chrN.fasta.gz`
  in `genomes.zip` of Zenodo 13900918, CC BY 4.0, read by byte range), the same 1,310,720 bp.

## Labels

Each map is the mean of the model's output on the sequence and on its reverse complement (the owner's choice; the
reverse complement's map is turned back to the forward orientation before averaging), computed on the GPU in IEEE
fp32 with TF32 off. With $`M`$ a map's
upper-triangle values excluding the first two diagonals (130,305 values), for haplotype $`h`$ in window $`w`$:

$$
D_{\mathrm{ref}}(h, w) = 1 - \rho_S(M_h, M_{\mathrm{ref}}), \qquad D_{\mathrm{anc}}(h, w) = 1 - \rho_S(M_h, M_{\mathrm{anc}}),
$$

with $`\rho_S`$ the Spearman correlation (average ranks). $`D_{\mathrm{ref}}`$ is the primary label;
$`D_{\mathrm{anc}}`$ is recorded only. A person's label is the mean over their two haplotypes (the owner's choice; the
page gets no phase).

## Model

- **Candidates.** A window's single-nucleotide variants, over its whole 1,310,720 bp input (the context the model
  sees, beyond the 1,048,576 bp the map covers), with at least 10 copies of each allele among the fit individuals'
  3,438 haplotypes.
- **Feature.** A person's alternate-allele count of a variant, 0, 1 or 2 (the sum of the two haplotypes' indicators).
- **Selection.** At most ten variants a window, jointly, on the fit individuals only: the LARS-lasso path
  (scikit-learn's `lars_path`, method `lasso`, centred features and labels, no scaling, at most 100 steps) from the
  largest penalty down;
  the selected set is the non-zero coefficients at the first knot where ten are non-zero, or at the path's end if it
  never reaches ten. Never by single-variant ranking.
- **Fit.** A ridge regression per window on the selected features, the penalty from
  $`\{10^{-3}, 10^{-2}, 10^{-1}, 1, 10\}`$ chosen by validation $`R^2`$ (ties to the smaller penalty, as D1 v1), refitted on fit
  and validation together at the chosen penalty. The twelve models are one block-diagonal linear map, evaluated under
  CKKS on a person's encrypted counts (TenSEAL in Python, node-seal in the page), as D1 v1.
- **Comparators,** on the same split: the super-population comparator (the fit individuals' mean of the label per
  super-population) and the best single-variant model (an ordinary least-squares line on one candidate, fitted on the
  fit individuals, the candidate with the highest validation $`R^2`$, refitted on fit and validation).

## Criteria

- **Criterion 1:** at least six of the twelve windows reach a test $`R^2`$ of at least 0.5 that is above both
  comparators' test $`R^2`$.
- **Criterion 2:** under CKKS, every test person's decrypted outputs within $`10^{-4}`$ of the plaintext ones.

The card ships only if both hold (and not before 2026-12-19). Reported whatever holds: every window's figures, the
share of the label the window's best single variant explains (its test $`R^2`$), and the secondary label's figures by
the same method.

## Display, if the card ships

The owner's choice of 2026-11-26: in the genomics page's Models tab, a 2D map, a three.js height surface, and a
classical-MDS chromatin illustration labelled as resting on an assumed contact-to-distance conversion.

## Gates passed before freezing

- The PyTorch port equals TensorFlow 2.21 on the CPU within $`10^{-4}`$ (the largest absolute difference of the map):
  on eight sequences for fold 0 (2026-11-27, $`4.3 \times 10^{-6}`$) and on one sequence for every other fold used
  (2026-12-12, at most $`3.3 \times 10^{-6}`$).
- The GPU port, in IEEE fp32 with TF32 off as the labels run, equals the CPU port within $`10^{-4}`$ on the same
  eight sequences (2026-12-13, at most $`1.3 \times 10^{-6}`$).

## Clarifications of the draft, before any label

- Window 0 is in no fold (the draft assumed every window is); the fixed rule above.
- The draft's "allele indicators" is the alternate-allele count, because the label is a mean over two haplotypes.
- The draft's "the largest penalty with at most ten non-zero" is read as the first knot of the path with ten.
- The candidate floor (10 copies of each allele) is new, so the single-variant comparator cannot pick a variant seen
  in a handful of people.
- The refit on fit and validation, and the single-variant comparator's selection by validation, follow D1 v1.
- The candidates span the whole input, not only the window the map covers: the model sees the context, so a variant
  there can move the map.
- TF32 is off on the GPU: PyTorch 2.15 runs cuDNN convolutions in TF32 by default (10 mantissa bits), and the GPU
  check is run in the setting the labels use.
