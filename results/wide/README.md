# Does body-region-specific attention improve musculoskeletal radiograph classification?

**Phase 08 · 16 December 2026 · MultiBoneX V2 development analysis**

Giving each candidate body region its own spatial weighting improved validation discrimination over two ways of sharing spatial weights. The separate EfficientNet-B3 with Convolutional Block Attention Module (CBAM) benchmark remains competitive. Stop development training and review the [proposed confirmation plan](../../docs/CONFIRMATION_PLAN.md). The official test set is still sealed.

## What the controls isolate

Imagine an image for which the network considers both wrist and forearm plausible. With independent attention, the wrist and forearm classifiers can summarize different locations in the same feature grid. With shared attention they get the same visual summary and can still interpret it differently through the anatomy embedding. No true region is provided at inference.

All three pooling variants use EfficientNet-B3, 10,843,284 parameters, eleven blocks of 64 hidden units, matched initialization, seed-specific batches and training settings. They differ in how the 196 local features are weighted.

- **Independent regional attention** applies a spatial softmax to each block's scores and keeps the resulting eleven summaries separate.
- **Averaged attention maps** normalizes each block separately and averages the eleven maps. Every region receives the same summary.
- **Wide shared attention** sums the eleven raw scores per cell, divides by the square root of eleven and applies one spatial softmax. This is a single 704-unit scorer. It avoids averaging already normalized maps.

The comparison tests whether preserving separate summaries helps at equal parameter count. The training gradients also change with this choice. CBAM uses a different head and joint cross-entropy, so it answers the practical question of whether a simpler benchmark works as well. See the [phase 07 decision recorded before phase 08](../matched_cbam/README.md).

## Results across three training seeds

For each radiograph we sum the 11 positive joint probabilities. We compute the area under the receiver operating characteristic curve (AUROC) for positive versus negative release labels separately within each true region, then average equally across regions and seeds. Scores are averages of individual models. No ensemble is used.

| Model | Mean regional AUROC | Joint 22-class macro F1 | Joint accuracy | Brier score ↓ | Mean training minutes |
|---|---:|---:|---:|---:|---:|
| Independent regional attention | 87.54% | 76.66% | 77.89% | 0.1833 | 40.4 |
| Wide shared attention | 85.86% | 72.86% | 75.90% | 0.1957 | 33.0 |
| Averaged attention maps | 86.36% | 73.94% | 76.03% | 0.1909 | 34.7 |
| EfficientNet-B3 with CBAM | 87.34% | 76.02% | 77.98% | 0.1808 | 30.6 |

| Independent minus comparator | AUROC difference in percentage points | Paired 95% interval | Exploratory 98.33% interval |
|---|---:|---:|---:|
| Wide shared attention | +1.68 | +0.51 to +2.96 | +0.28 to +3.28 |
| Averaged attention maps | +1.18 | +0.19 to +2.38 | −0.09 to +2.64 |
| EfficientNet-B3 with CBAM | +0.20 | −1.26 to +1.77 | −1.61 to +2.25 |

All twelve checkpoints used the same 1,826 validation images in 1,547 image families. We resampled families together for all models, using the first 3,000 valid draws. Three of 3,200 candidate draws lacked a required status in a region. The wider Bonferroni intervals address these three comparisons only. They show weaker evidence against the averaged-map control. Neither set of intervals accounts for repeated validation use, checkpoint selection or retraining. Families may span fewer identifiable relationships than patient records would capture.

CBAM had slightly higher accuracy, lower Brier score and shorter training time. We cannot establish superiority or equivalence to CBAM. The original early-versus-late pilot also showed little overall gain. Treat architecture selection as exploratory.

## The three new Kaggle runs

| Run | Best / stopped epoch | Wide AUROC | Independent AUROC | Difference in points | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| [Seed 17](../../notebooks/08a_wide_seed17.ipynb) | 10 / 17 | 85.92% | 87.33% | +1.41 | −0.43 to +3.48 |
| [Seed 41](../../notebooks/08b_wide_seed41.ipynb) | 15 / 22 | 85.61% | 87.31% | +1.70 | −0.30 to +3.52 |
| [Seed 73](../../notebooks/08c_wide_seed73.ipynb) | 22 / 29 | 86.04% | 87.98% | +1.95 | +0.24 to +3.97 |

Independent attention improved joint macro F1 by 3.79 points (95% interval +2.23 to +5.42) and accuracy by 1.99 points (+0.94 to +3.02) over wide sharing. This corresponds to 36.3 more correct joint predictions per seed on average, with 35.3 fewer errors in which anatomy was correct but status was wrong. Differences use unrounded values.

## Exploratory checks

- Ten of eleven regional mean differences favored independent attention over wide sharing. The largest, foot (+7.20 points), had just 27 images. The gain averaged +1.07 after removing ankle and foot, +1.88 on singleton families and +1.68 with inverse-family weighting. The primary endpoint retains all eleven regions.
- Restricting checkpoint choice retrospectively to the first 17 logged epochs left +1.64 points over wide sharing, +1.16 over averaged maps and +0.05 over CBAM. The learning rate still followed the original 35-epoch schedule.
- On the top predicted anatomy, the ten most heavily weighted cells of 196 carried 48.34% of the attention for wide sharing, 31.88% for independent attention and 26.52% for averaged maps. The most concentrated maps scored lowest. This weakens an explanation based on concentration alone. There is no verified lesion localization endpoint.
- Masking an 11-pixel border on all four sides reduced both scores and left a +2.27 point gain over wide sharing. This perturbation can hide anatomy or introduce artificial edges. Source effects remain possible.

## Reproduction and custody

The three executed notebooks, ZIP integrity, hashes, [trainer revision](https://github.com/nithoukhan1/MultiBoneX/commit/795ee459f2b64f106cf9190cadbbd420ae493bf3), split, prediction order, training histories, final checkpoint metadata and recomputed validation scores passed audit. All used 7,306 training examples, a 35-epoch ceiling and seven epochs of patience. Replaying the three best checkpoints produced zero changes in winning class across 5,478 predictions. Maximum absolute probability discrepancies were below 0.000005. No BoneFract or official test scores were computed.

With the private data, previous verified runs and CUDA environment in place, run from the study directory.

~~~text
python scripts/audit_pilot.py --wide
python scripts/compare_capacity.py --wide
python scripts/check_wide.py
python scripts/summarize_controls.py
~~~

The last script verifies all twelve candidate checkpoints, recreates the cross-model comparisons and writes a private candidate register. The two plotting scripts render comparison.png and overview.png locally. Executed exports, predictions, receipts, best.pt and last.pt remain private. Saved-version URLs remain pending.

[Four models](four_models.csv) · [Three contrasts](all_contrasts.csv) · [New runs](models.csv) · [Differences](effects.csv) · [Regions](regions.csv) · [Secondary metrics](secondary.csv) · [Joint intervals](joint_intervals.csv) · [Sensitivity](sensitivity.csv) · [Attention](attention.csv) · [Borders](borders.csv)
