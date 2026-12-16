# Matched CBAM comparison on MultiBoneX V2

**16 December 2026. Independent regional attention has no clear advantage over EfficientNet-B3 with CBAM.** The mean difference was +0.20 AUROC percentage points (paired 95% interval −1.26 to +1.77). CBAM led on two of three seeds. This does not establish equivalence. The defensible result is narrower. Independent pooling improved on the particular averaged-map control in [phase 06](../capacity/README.md). Neither architectural novelty nor superiority over the published paper follows from this comparison.

## What was compared

Both systems started with the same pretrained EfficientNet-B3 weights and used the same development split, augmentation, seed-specific batch schedule, float32 precision, optimizer, 35-epoch cosine schedule and patience seven. Both selected the earliest highest validation AUROC averaged equally across the 11 body regions. The 22-class convolutional block attention module (CBAM) baseline used joint cross-entropy and 11,025,056 parameters. The regional system used separate attention maps and factorized probabilities with 10,843,284 parameters. Its anatomy and conditional status losses have equal weight. This practical comparison varies several architectural features. The previous mixed-precision 03a run is excluded.

One image produces one score by summing all positive joint probabilities. True region is used only for grouping scores in the primary analysis. Positive and negative refer to the release labels. This is a V2 development comparison. It does not reproduce a V1 evaluation or demonstrate fracture localization. All official test images remained sealed.

| Training seed | CBAM, best / stopped | CBAM AUROC | Independent AUROC | Independent minus CBAM, points | Paired 95% interval |
|---|---|---:|---:|---:|---:|
| 17 | 15 / 22 | 0.8759 | 0.8733 | −0.26 | −2.23 to +1.89 |
| 41 | 10 / 17 | 0.8765 | 0.8731 | −0.35 | −2.66 to +1.59 |
| 73 | 14 / 21 | 0.8677 | 0.8798 | +1.21 | −0.61 to +3.38 |
| Mean | | 0.8734 | 0.8754 | +0.20 | −1.26 to +1.77 |

We used the first 3,000 valid paired bootstrap draws from 1,547 supplied validation image families. The same family multiplicities were used for all six checkpoints. Each draw recomputed the regional AUROCs and averaged the seed differences. Three of 3,200 generated draws lacked a required status in at least one region. These percentile intervals describe sampling uncertainty on this fixed split, conditional on validation-selected checkpoints. Repeated development, retraining and selection uncertainty are outside the intervals. Image families cannot guarantee patient-level independence.

## What changes with the endpoint?

| Metric, three-seed average | CBAM | Independent | Difference |
|---|---:|---:|---:|
| Pooled binary AUROC | 0.8626 | 0.8665 | +0.38 points |
| Average precision | 0.8734 | 0.8767 | +0.33 points |
| Joint 22-class accuracy | 77.98% | 77.89% | −0.09 points |
| Joint macro F1 | 76.02% | 76.66% | +0.64 points |
| Anatomy accuracy | 98.56% | 98.90% | +0.35 points |
| Brier score, lower is better | 0.1808 | 0.1833 | +0.0025 |
| Sensitivity | 77.91% | 77.13% | −0.78 points |
| Specificity | 80.16% | 80.20% | +0.04 points |

Paired 95% intervals span −1.28 to +1.10 points for joint accuracy and −1.13 to +2.57 for joint macro F1. Secondary intervals have no multiplicity adjustment. Sensitivity and specificity use thresholds selected separately on this same validation set. For the 22-class winner, CBAM alone was correct on 139.7 images per seed on average and independent attention alone on 138.0. Both missed 264.0. Average T4 run times were 30.6 and 40.4 minutes respectively, including different numbers of epochs.

## What explains the small mean?

- Foot had only 16 positive and 11 negative validation images. Its difference swung from +7.39 to −5.11 to +10.80 points. Omitting just foot reversed the mean to −0.21. Omitting both ankle and foot left +0.0006 points over nine regions. These diagnostic exclusions do not change the 11-region endpoint.
- Forearm favored independent attention in all three seeds (+1.42 points on average, 192 images). Wrist favored CBAM on average (2.50 points, 249 images). Seven upper-limb regions together favored CBAM by 0.25 points. The data do not support a general advantage in small regions.
- Inverse validation-family weighting yielded +0.05 points. Restricting validation to 1,362 images in singleton families yielded −0.34. These are scoring checks, with training held fixed.
- Masking the outer 11 pixels of each side reduced both scores. Independent attention averaged 0.8506 versus 0.8481 for CBAM, a difference of +0.26 points. Removing border content can also obscure anatomy and introduce a new edge. This check cannot exclude source effects.

## Additional exploratory checks

We conditioned the status score on the most probable anatomy and, separately, on the true region. Using the supplied region at inference was an oracle diagnostic. Independent attention changed from 0.8754 to 0.8769 with predicted routing and 0.8784 with the oracle. CBAM changed from 0.8734 to 0.8745 and 0.8737. The observed headroom from correcting routing is modest.

We also evaluated all 15 pairs of the six checkpoints by averaging their full 22-class probabilities equally. This was added after reviewing the primary results. All pairs require two predictions per image. Mean regional AUROC was 0.8808 for two CBAM seeds, 0.8854 for two independent-attention seeds, 0.8860 for mixed architectures at the same seed and 0.8878 for mixed architectures at different seeds. These pairs reuse checkpoints and cases. The small gain over pairing two independent models gives limited support for an additional fusion module. No ensemble was selected for testing.

## Audit

All three Kaggle ZIPs passed CRC and artifact hash checks. The executed code matched the original fixed-path setup on seeds 17 and 73 and the revised discovery setup on seed 41. All three used [the same trainer](https://github.com/nithoukhan1/MultiBoneX/commit/94b806a133c855c65a1f6a3564d5c28a1c781015). The failed seed-41 setup attempt remains recorded separately. We verified the split, identity and label order of the 1,826 validation images, 7,306 training count, 3,094 disjoint pairs per epoch, schedules, stopping, last checkpoint metadata and recomputed metrics. Replaying each best checkpoint gave identical winning labels, with maximum probability differences below 0.000006. Original exports, best and last checkpoints, executed notebooks, per-image predictions and receipts are private. Saved-version URLs remain pending.

## Decision before any phase 08 training

Keep the main claim specific to the independent versus averaged-map comparison. One open question is whether averaging normalized spatial maps made that control less effective. To test this, the next control combines the 11 blocks of 64 hidden units into a single wide scorer **before** spatial normalization. At each location sum the 11 raw scores, divide by the square root of 11 to match the initial scale in expectation, then apply one spatial softmax. All region candidates receive that same map. This implements one 704-unit hidden layer in blocks. The starting weights, parameter count, anatomy embeddings, data and training schedule match independent attention.

Compare independent minus wide shared attention over all 11 regions with the same three-seed averaging, family bootstrap, secondary metrics and region checks. Use the existing independent checkpoints. No additional hyperparameter search. If the advantage disappears, report sensitivity to the shared implementation and retire a general specialization claim. A consistent gain over both shared controls would justify a frozen confirmation protocol for the pooling comparison. Neither result can establish a gain over CBAM by itself. Keep the test set closed pending a separate freeze.

- [08a wide shared scorer, seed 17](../../notebooks/08a_wide_seed17.ipynb)
- [08b wide shared scorer, seed 41](../../notebooks/08b_wide_seed41.ipynb)
- [08c wide shared scorer, seed 73](../../notebooks/08c_wide_seed73.ipynb)

The jobs are independent. Use separate private notebooks with the same MultiBoneX input, internet and one GPU. Use Save Version and Run All, saving each complete ZIP and executed notebook under the launcher stem. Each launcher includes automatic V2 input discovery and pins [revision 795ee45](https://github.com/nithoukhan1/MultiBoneX/commit/795ee459f2b64f106cf9190cadbbd420ae493bf3). Local training-only checks verified equal initialization, equivalence to one wide layer, gradients, one epoch and reload for all seeds. All three runs have since been verified. See the [phase 08 comparison](../wide/README.md).

## Reproduce

With private study inputs, phase 07 exports, verified independent archives, prior border results, pretrained weights and CUDA, run from the study directory

~~~text
python scripts/audit_pilot.py --cbam
python scripts/compare_capacity.py --cbam
python scripts/check_matched_cbam.py
python scripts/test_capacity.py
python scripts/build_wide.py
~~~

[Models](models.csv) · [Primary differences](effects.csv) · [Secondary outcomes](secondary.csv) · [Joint intervals](joint_intervals.csv) · [Regions](regions.csv) · [Sensitivity](sensitivity.csv) · [Borders](borders.csv) · [Routing](routing.csv) · [Paired errors](joint_errors.csv) · [Pair averages](pair_averages.csv). The comparison script renders comparison.png locally.
