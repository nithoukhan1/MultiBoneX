# MultiBoneX V2 matched pilot, seed 17

15 December 2026. Development results on 1,826 validation images after training on 7,306 images. The official test set remains closed. The score is the unweighted mean of the 11 within-region positive/negative AUROCs. The source status labels define the target.

| Anatomy and pooling method | Best epoch | Stopped | Mean regional AUROC |
|---|---:|---:|---:|
| Anatomy after pooling | 11 | 18 | 0.8538 |
| Anatomy before pooling | 12 | 19 | 0.8587 |
| Anatomy after pooling with ranking | 12 | 19 | 0.8616 |
| Anatomy before pooling with ranking | 18 | 25 | 0.8596 |
| Independent attention per region | 16 | 23 | 0.8733 |

## Why 35 epochs?

We set a common maximum of 35 for fine-tuning ImageNet-pretrained EfficientNet-B3 within a Kaggle pilot budget. This is a design choice. We have no experiment establishing an optimal maximum. Each epoch uses all 7,306 training images in 229 batches of up to 32. After each epoch we keep the highest validation mean regional AUROC and stop after seven consecutive epochs without a new high. All eight development runs stopped early, including the three [baselines](../baselines_seed17/README.md).

For anatomy before pooling with ranking, training loss fell from 0.0594 at epoch 18 to 0.0393 at epoch 25. Validation joint log loss rose from 1.0929 to 1.2721, while mean regional AUROC slipped from 0.8596 to 0.8575. This is consistent with overfitting. All five pilot runs had minimum joint validation loss at epoch 4. Log loss penalizes confident mistakes, while AUROC measures ranking. We retain the AUROC rule chosen before training.

Replaying the recorded histories with patience five would have stopped both the plain 22-class and direct binary baselines at epoch 12, missing their later peaks at 22 and 24. Patience seven allowed those recoveries. No observed run reached the ceiling. Changing the maximum to 100 in the [trainer](../../scripts/train_pilot.py) also changes the [cosine learning-rate schedule](https://docs.pytorch.org/docs/2.11/generated/torch.optim.lr_scheduler.CosineAnnealingLR.html). That would be a separate experiment.

## What the comparison shows

- Conditioning before pooling improved AUROC over conditioning after pooling by 0.49 percentage points, below the +2 point planning target. The descriptive paired 95% bootstrap interval spans -1.18 to +2.07 points. Both a loss and a useful gain remain plausible. The estimate varies by region. The ankle result was -5.56 points on just 37 images. Omitting ankle for a sensitivity check gives +1.09 points across ten regions. All eleven remain in the primary endpoint.
- Adding ranking gained 0.78 points with late conditioning and 0.09 points with early conditioning. The interaction was -0.69 points (interval -3.30 to +1.84). We have no clear evidence of synergy.
- Independent regional attention had the highest pilot score. Early conditioning with ranking trailed it by 1.37 points. The earlier 22-class attention baseline scored 0.8780 using a different batching and precision protocol. Its comparison is contextual.
- Intervals use 3,000 valid paired resamples of the supplied image families. Each draw requires both statuses in each region. These intervals describe validation sampling variability for selected checkpoints. They omit training-seed and checkpoint-selection uncertainty. Family IDs do not establish patient independence.

## Replication plan recorded on 15 December

Run [late conditioning](../../notebooks/05a_late_seed41.ipynb) and [early conditioning](../../notebooks/05b_early_seed41.ipynb) without ranking, using training seed 41 and the same split and schedule. Use separate private Kaggle sessions with one GPU each, internet enabled, and the same MultiBoneX input. Use Save Version and Run All. Archive both executed notebooks and complete output ZIPs privately. Both launchers passed local training-only checks. Both runs were verified on 16 December. See [the two-seed comparison and next run](../replication_seed41/README.md).

## Reproduction

See the [pilot instructions](../../docs/PILOT_RUNS.md), [model and epoch table](models.csv), [regional breakdown](regions.csv) and [paired differences](contrasts.csv). CSV differences are on a 0 to 1 AUROC scale. Sensitivity and specificity use thresholds selected on this validation set.

With the original local inputs and baseline archive, run `python scripts/audit_pilot.py` on a CUDA machine and then `python scripts/compare_pilot.py` to rebuild the tables and local epochs.png plot. Checks covered ZIP integrity, code cells, checksums, split identity, batch schedules, stopping and metric recomputation. Replaying all five best checkpoints gave no changes in the winning joint class and maximum absolute probability differences below 0.000004. Raw predictions, executed notebooks, images and weights remain private.
