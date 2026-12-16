# When does anatomy-specific pooling help?

**MultiBoneX V2 • Phases 09–11 • 17 December 2026 • Development results**

Independent attention improved how the hierarchical classifier pools intermediate features. The complete hierarchical model usually trailed a plain classifier on the four additional backbones. Report both findings together. These experiments support a controlled comparison of visual evidence aggregation. They do not support a general superiority claim.

## Individual experiments

Each section gives the best and stopping epochs, training time, validation metrics, same-seed comparisons, regional extremes and error counts for every new run.

| Phase | Runs | Review |
|---|---:|---|
| 09 | 4 | [EfficientNet-B3 at seed 17](09.md) |
| 10 | 8 | [EfficientNet-B3 at seeds 41 and 73](10.md) |
| 11 | 15 | [DenseNet-121](11a.md) |
| 11 | 15 | [ResNet-50](11b.md) |
| 11 | 15 | [ConvNeXt-Tiny](11c.md) |
| 11 | 15 | [Swin Transformer Tiny](11d.md) |

The 72 new runs plus 12 previously verified EfficientNet-B3 controls give 84 matched validation checkpoints. The five-by-five comparison uses 75. The nine other checkpoints are the EfficientNet-B3 binary, uniform-pooling and averaged-map controls. Earlier pilots remain in the [tracker](../../docs/TRACKER.md) and are excluded from these means. All runs share 7,306 training images and 1,826 validation images. No official test or BoneFract performance has been measured.

## What is being compared?

- Plain, added Squeeze-and-Excitation (SE) and Convolutional Block Attention Module (CBAM) predict the 22 classes from the final feature stage. For SE, the added gate follows the backbone.
- Both hierarchical variants use the final representation for anatomy and the intermediate 14 × 14 grid for conditional status, plus a region embedding. Wide sharing combines scores before spatial normalization. Independent attention retains eleven region-specific summaries. The two variants have the same parameter count and initialization within each backbone. Changing how weights are shared also changes gradients.
- The primary validation score is the area under the ROC curve for positive versus negative release labels, computed separately within each true region, then averaged equally across 11 regions. The model takes only images at inference. For 22-class probabilities we sum the positive entries. Each reported model mean averages three individual training seeds. No ensemble was selected.

## Three-seed mean regional AUROC (%)

| Backbone | Plain | Added SE | CBAM | Wide shared | Independent |
|---|---:|---:|---:|---:|---:|
| EfficientNet-B3 | 86.95 | 86.90 | 87.34 | 85.86 | **87.54** |
| DenseNet-121 | **87.68** | 87.57 | 86.60 | 86.45 | 86.50 |
| ResNet-50 | 86.93 | **87.62** | 86.95 | 83.89 | 85.12 |
| ConvNeXt-Tiny | 88.01 | 87.82 | **88.13** | 85.69 | 86.67 |
| Swin Transformer Tiny | 87.81 | 87.55 | **88.23** | 86.66 | 86.92 |

**EfficientNet-B3.** Independent attention beat binary-only training (86.52%), uniform local pooling (86.61%) and the plain model on all three seeds. Its estimated improvements over these three were +1.02, +0.93 and +0.59 percentage points respectively. All three regional AUROC intervals included zero. The improvement in joint macro F1 over uniform pooling was +2.35 points (95% interval +0.88 to +4.01). Binary-only training has no joint output.

**DenseNet-121.** Specialization changed regional AUROC by just +0.05 points. Plain classification outperformed independent attention on every seed. The small mean gap between plain and added SE depends on which outcome is chosen.

**ResNet-50.** Independent attention recovered +1.23 points over wide sharing. It remained 2.50 points behind added SE, the largest of its observed deficits against the conventional methods. ResNet-50 with added SE had the highest mean joint accuracy (78.15%).

**ConvNeXt-Tiny.** Independent attention improved joint accuracy by +2.14 points against wide sharing. Plain classification led mean macro F1 at 76.98%. The CBAM variant led its backbone on regional AUROC by 0.12 points over plain. Checkpoints peaked early, averaging epoch 6.4 across methods.

**Swin Transformer Tiny.** CBAM gave the highest mean regional AUROC (88.23%) and lowest mean binary Brier score (0.1641). Its AUROC lead over ConvNeXt-Tiny with CBAM was only +0.10 points (95% interval −1.21 to +1.42). Its lead over EfficientNet-B3 independent attention was +0.69 (−0.88 to +2.37). Neither comparison identifies a clear winner. For pooled binary AUROC, plain DenseNet-121 led at 86.96%. Keep the regional endpoint fixed.

## Paired differences across backbones

Each comparison subtracts a same-backbone, same-seed reference from independent regional attention. Differences and intervals use unrounded values in percentage points.

| Reference | Higher AUROC pairs | Mean regional AUROC change (95% interval) | Joint macro F1 change (95% interval) |
|---|---:|---:|---:|
| Wide shared attention | 13/15 | +0.84 (+0.25 to +1.40) | +2.05 (+1.40 to +2.75) |
| Plain 22-class | 4/15 | −0.92 (−1.90 to −0.06) | −0.40 (−1.34 to +0.50) |
| Added SE | 2/15 | −0.94 (−1.96 to −0.09) | +0.01 (−0.96 to +0.97) |
| CBAM | 3/15 | −0.90 (−1.93 to +0.03) | +0.43 (−0.54 to +1.42) |

The method was selected using EfficientNet-B3 development results. Restricting analysis to the four subsequent backbones gave +0.63 points over wide sharing (+0.01 to +1.22) and −1.30 against plain classification (−2.25 to −0.46). Independent attention outperformed plain in only one of those twelve paired runs. The mean advantage over wide sharing on each of the four new backbones individually had a 95% interval crossing zero. The corresponding interval excluded zero on EfficientNet-B3.

Compared with wide sharing, the five-backbone mean gain was +0.65 points after dropping ankle and foot and +0.78 on singleton families. Against plain classification, those estimates were −0.76 and −1.37. Independent attention improved on wide sharing in ten of eleven regions averaged across backbones. It trailed plain in ten of eleven. Wrist remained particularly difficult (73.67% independent, 74.86% plain, 72.44% wide). Foot and ankle have only 27 and 37 validation images. These sensitivity analyses were exploratory.

The joint error breakdown explains much of the difference. Average status-only mistakes per 1,826 images were 416.9 for wide sharing, 395.3 for independent attention and 386.4 for plain classification. Independent attention had high anatomical accuracy (98.67%). The priority is status discrimination within regions.

### Would knowing the correct anatomy close the gap?

As a post hoc diagnostic, we used the supplied region to select its two joint probabilities for each validation image. We divided the positive probability by their sum. This diagnostic uses extra label information unavailable in our image-only experiment. It changes how existing predictions are read, without retraining. It is neither an upper bound nor a new model score.

| Method | Image alone | Given correct region | Change in percentage points |
|---|---:|---:|---:|
| Independent regional attention | 86.55% | 86.77% | +0.22 |
| Wide shared attention | 85.71% | 85.75% | +0.04 |
| Plain classifier | 87.48% | 87.54% | +0.06 |

The gap to plain classification shrank from 0.92 to 0.76 points using unrounded scores. Even with the correct region, independent pooling trailed plain on the same four additional backbones. This supports testing the features used for conditional status prediction. It cannot identify the cause of the gap. See the [75 paired readings](known_region.csv).

## Audit, uncertainty and limitations

The 72 jobs used 1,350 epochs and approximately 43.15 cumulative T4 hours. Median best epoch was 10 and median stopping epoch 17. Only 10g, 11b11 and 11d02 reached epoch 35. In 64 runs minimum validation loss occurred before maximum regional AUROC. The final epoch averaged 0.98 points below the selected epoch. These diagnostics support retaining the stopping policy for matched comparisons. They cannot establish an optimal epoch budget.

Notebook code, archive CRC, SHA-256 digests, split, batch plans, schedules, labels, saved predictions, recorded metrics and last checkpoint metadata were checked. The 11d05 notebook ended after successful training without executing its final checks. The original launcher verification cell was rerun locally against its original ZIP. The archived notebook remains unchanged. Pretrained weights and each selected model were checked locally. All 131,472 replayed validation predictions across the 72 new runs retained the original winning class. Individual predictions, returned notebooks, full ZIPs and checkpoints remain private. The last checkpoint including optimizer state stays inside each original ZIP to avoid duplicate storage. Saved-version URLs were not included with the returned paths.

For each comparison the same image-family multiplicities were applied across all checkpoints. We computed 3,000 valid paired percentile bootstrap draws from the 1,547 validation families, using seed 17. The sampling unit is an image-similarity family. Patient independence cannot be established. Reported intervals condition on the chosen checkpoints, fixed seeds and five specific backbones. Repeated model selection, new training samples, other architectures and external distribution shifts are outside them. The many contrasts are exploratory and unadjusted. At 99% the five-backbone AUROC difference over wide was +0.04 to +1.59, and against plain was −2.22 to +0.24. Use these as sensitivity checks only. The same validation sample across all runs is a single cohort.

## What to run next

See the [proposed Phase 12 decision](../../docs/PHASE_12_DECISION.md). Leave the holdout closed. The strongest current question is whether the status branch benefits from access to final-stage features when pooling and output structure are held constant.

## Supporting files

[All runs](runs.csv) · [Three-seed means](means.csv) · [Contrasts](contrasts.csv) · [Regional means](regions.csv) · [Run by region](regional_runs.csv) · [Epoch histories](curves.csv). The contrasts file multiplies all differences including Brier by 100. Lower Brier is better. The local report script also renders backbones.png and attention_comparison.png.

~~~text
python scripts/audit_09_11.py
python scripts/replay_09_11.py
python scripts/compare_09_11.py
python scripts/report_09_11.py
python scripts/diagnose_region_09_11.py
~~~

Run locally with the verified V2 tree, Kaggle exports, original weights and previous archive. The first two checks are independent. The final comparison requires both audit records for each run.
