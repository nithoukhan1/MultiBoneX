# Phase 13 · Does ranking the added evidence improve classification?

**17 December 2026 · MultiBoneX V2 · Validation only**

The complete dual-reference method produced no demonstrated improvement in regional AUROC. It lost 3.29 percentage points of 22-class macro F1 and 2.06 points of accuracy against the original independent attention model. Uniform pooling was competitive on regional discrimination and had the lowest Brier score among these models.

[Individual seeds and regions](details.md) · [All fits](runs.csv) · [Means and standard deviations](means.csv) · [Paired contrasts](contrasts.csv) · [Regional means](regions.csv) · [Epoch histories](epochs.csv) · [Correction switches](correction_switches.csv) · [Protocol](../../docs/PHASE_13.md)

## Main comparisons

All models use ConvNeXt-Tiny. Scores average three separately trained models with seeds 17, 41 and 73. Regional AUROC averages the eleven within-region positive versus negative AUROCs equally. A lower Brier score means less squared error in status probabilities. Macro F1 and accuracy measure the joint region and status prediction.

| Model | Regional AUROC | Macro F1 | Accuracy | Brier ↓ | Sensitivity | Specificity | Minutes per fit |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain 22-class classifier | 88.01% | 76.98% | 77.24% | 0.1658 | 70.24% | 85.64% | 41.9 |
| Convolutional Block Attention Module | **88.13%** | 76.00% | 76.76% | 0.1754 | 67.41% | 87.79% | 47.1 |
| 12B · Independent attention | 87.54% | **78.24%** | **78.50%** | 0.1823 | 73.97% | 84.75% | 91.7 |
| 13A · Uniform pooling | 87.76% | 77.35% | 78.02% | **0.1591** | 74.38% | 83.49% | 46.8 |
| 13B · Residual attention | 87.39% | 77.00% | 76.93% | 0.1831 | 69.09% | 86.18% | 56.8 |
| 13C · Ordinary ranking | 87.49% | 77.09% | 76.71% | 0.1763 | 70.95% | 84.07% | 49.7 |
| 13D · Uniform-reference ranking | 87.45% | 77.31% | 78.15% | 0.1784 | 72.22% | 85.89% | 60.5 |
| 13E · Dual-reference ranking | 87.28% | 74.95% | 76.43% | 0.1754 | 73.74% | 81.38% | 45.8 |

Sensitivity and specificity use 0.5. Fit times include different numbers of epochs under the same stopping rule. They cannot establish inference speed.

![Differences from 12B across three endpoints](comparison.png)

## What each experiment established

**13A · Uniform pooling.** Equal pooling trained from initialization gained 0.22 regional AUROC points over 12B, with a paired 95% interval from −0.64 to +1.16. Its Brier difference was −0.0232 [−0.0307, −0.0158]. It used 91,520 fewer parameters and stopped earlier. Its macro F1 and accuracy were slightly lower. This helps interpret the [earlier intervention](../phase12_attention/README.md). Replacing attention at inference in a trained 12B model had reduced accuracy to 72.42%. Training with equal weights from the beginning reached 78.02%. A trained model can depend on its attention maps even when another model learns to perform well without them.

**13B · Residual attention.** Against 13A, adding a bounded correction and supervising both baseline and corrected scores changed AUROC by −0.37 points and accuracy by −1.10. This comparison changes two design choices together. At fixed weights, enabling the correction changed only eight joint decisions per seed on average.

**13C · Ordinary ranking.** Compared with 13B, the additional ranking term changed AUROC by +0.10 points and accuracy by −0.22. AUROC was similar across seeds, but the three runs do not establish reliable superiority. The Brier score improved by 0.0068.

**13D · Uniform-reference ranking.** Against 13C, joint accuracy improved by 1.44 points [0.49, 2.38] while AUROC changed by −0.04. This was the strongest residual variant for joint accuracy and macro F1. It remained below 12B on both.

**13E · Dual-reference ranking.** The exchanged reference exceeded the uniform gap for 49.83% of the training pairs across all 43 epochs. This frequency measures which reference applied, not how often the hinge produced gradients. Compared with 13D, adding exchange changed regional AUROC by −0.17 points [−0.82, +0.69], macro F1 by −2.36 [−3.78, −1.02] and accuracy by −1.72 [−2.66, −0.80]. Comparing 13E with 12B gives the following.

| Endpoint | 13E minus 12B | Paired 95% interval |
|---|---:|---:|
| Regional AUROC | −0.26 points | −1.18 to +0.77 |
| Joint macro F1 | −3.29 points | −4.93 to −1.74 |
| Joint accuracy | −2.06 points | −3.04 to −1.02 |
| Brier | −0.0069 | −0.0146 to +0.0007 |

13E lost macro F1 and accuracy on every seed. At the fixed status threshold, it averaged 173.3 false positives and 235 false negatives, compared with 142 and 233 for 12B. Gains in finger and hand AUROC were offset by declines elsewhere. Ankle and foot have only 37 and 27 images. Excluding both in a sensitivity analysis shifts the mean AUROC difference to +0.13 points [−0.57, +0.86]. Keep all eleven regions for the primary analysis.

## Why the correction deserves scrutiny

We evaluated each residual checkpoint twice using identical image features and anatomy probabilities, once with the correction and once with the baseline status branch alone. For 13E, the correction changed the marginal positive probability by 0.0071 on average in absolute value. It altered about 14 of 1,826 joint predictions per seed, fixing 8.3 and introducing 5.7 errors on average. Its regional AUROC contribution was +0.043 points [−0.103, +0.193]. This small direct effect leaves open how training affected the shared encoder. It cannot explain the entire difference between separately trained models.

## Decision before test access

Pause architecture development. Retain the previously drafted primary comparison of independent versus both shared pooling controls on EfficientNet-B3. Evaluate the ConvNeXt-Tiny comparison between 12B and retrained uniform pooling as a secondary question. Report the entire residual series transparently. Keep the plain and CBAM comparisons visible.

The next step is a validation-only rehearsal of the [confirmation plan](../../docs/PHASE_13_REVIEW.md). Review source-specific status labels and split integrity, fix model inclusion and thresholds, then verify the evaluator against the archived predictions. Record the protocol and evaluator revision before any official test inference. No official test or external evaluation was performed. A useful research question is whether attention is needed when the uniform control gets its own training, and how that answer changes with the endpoint and feature grid.

## Evidence and limitations

All five executed notebooks matched the registered code. Each archive passed file, digest, split, seed, schedule, component-loss, best-epoch, final checkpoint and metric checks. Fifteen distinct best checkpoints reproduced all 27,390 winning classes on local replay. Maximum absolute probability discrepancy was below 0.000003. The five groups ran for 238 epochs and 12.99 cumulative GPU hours. The supplied files contained no saved-version URLs. Original ZIPs, executed notebooks, per-image predictions and checkpoints remain private.

Intervals use 3,000 paired percentile resamples of the 1,547 image-similarity families, keeping the same family draw across models and seeds. Family identity is a proxy for related images. Patient independence is unknown. Intervals are conditional on these checkpoints and exclude training variability, architecture search and repeated validation selection. All comparisons are exploratory and unadjusted. These results concern the released status labels. They cannot establish clinical utility or superiority on an independent test set.

The notebook comparison CSVs use 12B minus candidate. The [aggregate contrast table](contrasts.csv) uses candidate minus reference. All differences in that table are percentage points except Brier. The nine-region column excludes ankle and foot. Rows ending in _on and _off are local replay interventions and are distinct from independent training runs.

~~~text
python scripts/audit_phase13.py
python scripts/compare_phase13.py
python scripts/report_phase13.py
~~~

These commands require the private study archive, local V2 dataset, earlier verification receipts and original pretrained weights.
