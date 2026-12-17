# Phase 12 · Does the feature stage change the value of regional attention?

**17 December 2026 · MultiBoneX V2 · Validation only**

ConvNeXt-Tiny gained from using the final grid for independent attention. EfficientNet-B3 lost performance with the same change. Neither final-grid independent model beat the corresponding plain classifier on mean within-region status AUROC. ConvNeXt-Tiny with final-grid independent attention (12B) achieved the highest observed three-seed mean joint macro F1 and accuracy across the [previous comparisons](../cross_backbone/README.md) and Phase 12. The lead depends on the endpoint.

[Individual runs](individual_runs.md) · [All scores](runs.csv) · [Means](means.csv) · [Paired differences](contrasts.csv) · [Regional breakdown](regions.csv) · [Class F1](classes.csv) · [Epoch histories](epochs.csv) · [Decision before training](../../docs/PHASE_12_DECISION.md)

## What happened in each notebook?

Each number below averages the validation results from training seeds 17, 41 and 73. Each checkpoint was selected for regional AUROC. One model produced all three outcomes for its run.

| Backbone and model | Regional AUROC | 22-class macro F1 | 22-class accuracy | Brier ↓ | Minutes per fit |
|---|---:|---:|---:|---:|---:|
| ConvNeXt-Tiny plain | 88.01% | 76.98% | 77.24% | 0.1658 | 41.9 |
| ConvNeXt-Tiny + SE | 87.82% | 76.14% | 76.40% | 0.1678 | 38.7 |
| ConvNeXt-Tiny + CBAM | **88.13%** | 76.00% | 76.76% | 0.1754 | 47.1 |
| ConvNeXt-Tiny shared 14 × 14 | 85.69% | 74.44% | 75.21% | 0.1768 | 45.6 |
| ConvNeXt-Tiny independent 14 × 14 | 86.67% | 76.11% | 77.35% | 0.1697 | 53.6 |
| 12A · ConvNeXt-Tiny shared 7 × 7 | 86.47% | 74.68% | 76.60% | 0.1822 | 57.8 |
| **12B · ConvNeXt-Tiny independent 7 × 7** | 87.54% | **78.24%** | **78.50%** | 0.1823 | 91.7 |
| EfficientNet-B3 plain | 86.95% | 75.46% | 77.42% | 0.1804 | 26.9 |
| EfficientNet-B3 + SE | 86.90% | 75.26% | 77.40% | 0.1740 | 23.9 |
| EfficientNet-B3 + CBAM | 87.34% | 76.02% | **77.98%** | 0.1808 | 30.6 |
| EfficientNet-B3 shared 14 × 14 | 85.86% | 72.86% | 75.90% | 0.1957 | 33.0 |
| EfficientNet-B3 independent 14 × 14 | **87.54%** | **76.66%** | 77.89% | 0.1833 | 40.4 |
| 12C · EfficientNet-B3 shared 7 × 7 | 86.83% | 74.21% | 76.41% | 0.1750 | 18.4 |
| 12D · EfficientNet-B3 independent 7 × 7 | 86.88% | 75.46% | 76.73% | 0.1879 | 27.2 |

SE means an added Squeeze-and-Excitation gate. CBAM means Convolutional Block Attention Module. Wide shared attention provides one common spatial summary. Independent attention provides one per candidate anatomy. Both variants have the same number of parameters within a backbone and stage. Phase 12 used 28,039,628 parameters for ConvNeXt-Tiny and 11,022,484 for EfficientNet-B3. Changing stages also changes grid size, input channels and projection parameter count. The experiment estimates their combined effect.

## Paired validation differences

All differences use unrounded values, in percentage points. Each interval uses the same image families across checkpoints.

| Comparison | Regional AUROC (95% interval) | Joint macro F1 (95% interval) | Joint accuracy (95% interval) |
|---|---:|---:|---:|
| 12B minus plain ConvNeXt-Tiny | −0.47 (−1.77, +0.57) | +1.27 (−0.39, +2.89) | +1.26 (+0.13, +2.34) |
| 12B minus 12A | +1.07 (−0.33, +2.26) | +3.57 (+2.10, +5.16) | +1.90 (+0.79, +2.94) |
| 12B minus independent 14 × 14 | +0.87 (−0.28, +2.08) | +2.13 (+0.73, +3.59) | +1.15 (+0.02, +2.25) |
| 12D minus plain EfficientNet-B3 | −0.07 (−1.68, +1.25) | +0.00 (−1.75, +1.85) | −0.69 (−1.70, +0.33) |
| 12D minus 12C | +0.06 (−1.25, +1.05) | +1.26 (−0.38, +3.01) | +0.31 (−0.63, +1.26) |
| 12D minus independent 14 × 14 | −0.66 (−1.94, +0.55) | −1.19 (−2.92, +0.55) | −1.17 (−2.33, −0.02) |

**12A and 12B.** Shared pooling gained 0.78 points in regional AUROC on the final grid. Independent pooling gained 0.87. Subtracting those gains leaves only +0.09 (−1.23, +1.41) for the change in the independent advantage. The analogous macro F1 change was +1.90 (−0.25, +3.95). The data support an improvement in the complete 12B model on joint classification. They leave the contribution of a specific interaction between pooling and stage uncertain.

**12C and 12D.** Shared pooling gained 0.97 points in regional AUROC. Independent pooling lost 0.66 and declined in AUROC, F1 and accuracy at every seed. The independent advantage fell from 1.68 to 0.06 points. Its change was −1.63 (−3.58, −0.14). Switching every backbone to the final grid would discard this finding.

**Across both backbones.** The final independent models averaged −0.27 points against plain AUROC (−1.53, +0.71) and +0.56 against final shared pooling (−0.58, +1.41). Their macro F1 gain over shared pooling was +2.41 (+1.29, +3.67). In an exploratory cross-backbone comparison, the change in AUROC when moving independent pooling to the final grid differed by +1.53 points (+0.22, +2.94) between ConvNeXt-Tiny and EfficientNet-B3. These two backbones were deliberately selected using earlier validation outcomes.

## Why accuracy and AUROC can move in opposite directions

12B got an average of 1,433.3 of 1,826 joint labels correct, versus 1,410.3 for plain ConvNeXt-Tiny. Of those 23 additional correct classifications on average, 21 correspond to the net reduction in errors where the anatomy was right and the status was wrong. These are differences in counts. The same images need not improve at every seed.

Regional AUROC assesses how well the model ranks positive images above negative images within each true body region. The status score is the sum of 11 positive probabilities. Joint accuracy uses the largest single probability among 22 classes. A shift in scores can improve individual decisions while leaving the ranking largely unchanged. At a fixed binary threshold of 0.5, sensitivity rose from 70.24% to 73.97% while specificity fell from 85.64% to 84.75%. The binary Brier score worsened by 0.0165 (+0.0083, +0.0248). Brier measures squared probability error and does not isolate calibration.

Compared with plain ConvNeXt-Tiny, 12B improved F1 in 14 of 22 classes, accuracy in 7 of 11 regions and AUROC in 3 of 11. Wrist-positive F1 increased by 6.03 points while wrist AUROC fell by 0.23 points. Knee-positive F1 fell by 4.68. Foot and ankle have only 27 and 37 images. Averaging F1 over the other 18 classes left a +1.00 point difference. Mean AUROC excluding those two regions differed by −0.26 points. These breakdowns are exploratory.

**Cost.** The 12B runs averaged 29 epochs versus 12.7 for plain ConvNeXt-Tiny and took about 2.2 times as long. Comparing the highest validation AUROC in the first eight epochs for each seed gave 86.84% versus 88.00%. This post hoc check holds the epoch budget fixed and does not equalize wall time. The saved artifacts contain first-eight-epoch AUROCs but only selected-checkpoint F1 and accuracy. Only 12B seed 41 reached the 35-epoch cap, with its best score at epoch 29.

**Previous leaders.** Compared with ResNet-50 + SE, the observed accuracy lead was +0.35 points (−0.96, +1.65). Compared with Swin Transformer Tiny + CBAM, 12B had −0.69 regional AUROC points (−2.32, +0.73). Swin Transformer Tiny + CBAM remains the regional AUROC leader at 88.23%. Ranking first on a validation metric cannot establish superiority on the official test.

## Verification and uncertainty

The four notebooks matched their registered code cells. The ZIP contents, digests, configuration, schedules, class order, training histories, seed summaries, final checkpoint metadata and saved validation scores passed verification. We reloaded all 12 best checkpoints and replayed 21,912 predictions. No winning class changed. The largest absolute probability discrepancy was below 0.000005. The jobs ran for 233 epochs and 9.75 cumulative T4 hours. The 3,066 official test images stayed closed. Kaggle saved-version links were absent from the supplied paths.

All comparisons use the same 7,306 training images, 1,826 validation images and seeds 17, 41 and 73. The 48 checkpoints include 12 new fits and 36 previously verified references. The analysis used 3,000 paired percentile bootstrap resamples of 1,547 image-similarity families with random seed 17. The earlier 14 × 14 AUROC contrasts and intervals reproduced. Families are proxies, and patient independence is unknown. Intervals are conditional on fixed checkpoints and exclude training variation, architecture selection and repeated validation use. Comparisons are exploratory and unadjusted. All effects in contrasts.csv are percentage points except Brier, which remains on its original scale.

## Decision

Stop the architecture search under the [Phase 12 decision rules](../../docs/PHASE_12_DECISION.md). Carry forward the matched comparisons with the same original primary endpoint. The [proposed Phase 13 review](../../docs/PHASE_13_REVIEW.md) defines the next steps. No holdout evaluation has been authorized by this report.

~~~text
python scripts/audit_phase12.py
python scripts/compare_phase12.py
python scripts/report_phase12.py
~~~

These scripts need the local study archive and original ImageNet weights. The final command also renders comparison.png locally. Individual predictions, ZIPs, executed notebooks and checkpoints stay private.
