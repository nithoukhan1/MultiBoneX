# Does assigning each region its own attention map improve classification?

**16 December 2026.** Independent attention improved mean regional AUROC over the equal-parameter shared map by **1.18 percentage points** on the development split. The increase appeared in all three seeds. Ankle and foot had a large influence. This supports a focused comparison with the strongest earlier baseline. The official test set remains sealed.

## What changed

Both models use EfficientNet-B3, the same 11 scoring networks, candidate embeddings and output heads, with 10,843,284 parameters. Independent pooling uses each candidate's assigned normalized attention map. The control averages the 11 normalized maps before pooling during training and inference. This holds parameter count fixed. Map averaging can affect spatial sharpness and gradient flow, so the experiment cannot attribute the entire difference to anatomical specialization.

Phase 06 completes the [planned follow-up](../independent_attention/README.md). The original comparison of early versus late anatomy conditioning [remains inconclusive](../replication_seed41/README.md). The +2 point planning benchmark belonged to that earlier comparison. The question here arose during development and is exploratory.

## Matched validation comparison

The primary measure here is positive versus negative AUROC computed separately in each true region, then averaged equally over 11 regions. Each prediction uses the image alone and sums all positive joint probabilities. All runs use the same 7,306 training and 1,826 validation cases. Status refers to the source labels. Deltas below are independent minus shared in percentage points.

| Training seed | Shared AUROC | Independent AUROC | Difference | Paired 95% interval |
|---|---:|---:|---:|---:|
| 17 | 0.8582 | 0.8733 | +1.51 | -0.14 to +3.57 |
| 41 | 0.8688 | 0.8731 | +0.43 | -1.17 to +1.88 |
| 73 | 0.8637 | 0.8798 | +1.61 | -0.13 to +3.51 |
| Equal seed mean | 0.8636 | 0.8754 | +1.18 | +0.19 to +2.38 |

Each resample drew from 1,547 validation image families with replacement. The same family multiplicities applied to every checkpoint. We recomputed regional AUROCs and averaged the paired seed effects in each draw. We retained the first 3,000 valid draws. Three of 3,200 generated draws were skipped because at least one region lacked a status. Percentile intervals are conditional on this split and these selected weights. They do not cover new training runs, model selection or dataset shift. Each single-seed interval includes zero. Supplied families may not correspond to distinct patients.

## Secondary findings

| Endpoint, mean across seeds | Shared | Independent | Difference |
|---|---:|---:|---:|
| Pooled binary AUROC | 0.8605 | 0.8665 | +0.60 points |
| Binary average precision | 0.8658 | 0.8767 | +1.10 points |
| Joint 22-class macro F1 | 73.94% | 76.66% | +2.72 points |
| Joint accuracy | 76.03% | 77.89% | +1.86 points |
| Anatomy accuracy | 98.83% | 98.90% | +0.07 points |
| Brier score, lower is better | 0.1909 | 0.1833 | -0.0077 |

Paired 95% intervals for the differences were +1.17 to +4.33 points for joint macro F1 and +0.86 to +2.87 for joint accuracy. These descriptive secondary intervals have no multiplicity adjustment. Using the winning joint class, independent attention averaged 34 additional correct predictions on the 1,826 images. The net change comprised 33 fewer status-only errors, three fewer region-only errors and two more errors on both labels per seed. This is an aggregate comparison. Sensitivity and specificity in the [full results](models.csv) use thresholds optimized on the same validation data.

## Robustness and limitations

- Nine regions favored independent attention on average. Foot (+4.92 points, 27 images) and ankle (+4.09, 37) together contributed about 69% of the 11-region mean gain. Omitting both reduced it to +0.44 points. All 11 remain in the main comparison. Humerus (+2.36, 137) and wrist (+1.56, 249) also improved on each seed. Knee (-1.33, 45) and shoulder (-0.80, 227) declined on average.
- Leaving out any one region gave gains from +0.81 to +1.43 points. Inverse validation-family weighting yielded +1.23. Restricting validation to 1,362 singleton-family images yielded +1.42. These checks change scoring only. A new training split was not evaluated.
- Blacking out the outer 11 pixels of each side before normalization lowered mean AUROC for both arms. Independent attention remained ahead by 1.36 points (0.8506 versus 0.8370). This exploratory intervention can obscure anatomy and create a new edge. It cannot rule out acquisition or source shortcuts.
- Reassigning maps in ten cyclic shifts reduced independent attention AUROC by 9.10 points on seed 73 after drops of 11.61 and 8.91. The mean drop of 9.87 points describes disrupting trained models. The benefit over training the shared control is 1.18 points. Neither experiment verifies fracture localization.

## Audit trail

| Job | Model | Seed | Best / stopped epoch | Training minutes |
|---|---|---:|---:|---:|
| 06a | Shared | 17 | 10 / 17 | 27.2 |
| 06b | Shared | 41 | 25 / 32 | 48.1 |
| 06c | Independent | 73 | 25 / 32 | 50.6 |
| 06d | Shared | 73 | 12 / 19 | 28.8 |

The other two independent checkpoints are 04e and 05c. New exports match [revision 2c7e7fa](https://github.com/nithoukhan1/MultiBoneX/commit/2c7e7fa787e5ed41b74e7954d9ac00492d2923df). Checks covered executed cells, ZIP integrity, artifact hashes, split and label order, training pairs, schedule, logs, last checkpoint metadata and independent metric calculation. All four best checkpoints reproduced the 1,826 validation predictions with no change in the winning joint label and maximum absolute probability discrepancy below 0.000005. Private artifacts are archived under the corresponding seed and job. Kaggle saved-version links remain pending.

## Phase 07 plan, recorded before the comparison

The earlier 03a EfficientNet-B3 with convolutional block attention module (CBAM) reached 0.8780 on seed 17 with mixed precision and ordinary shuffled batches. We cannot infer superiority from the present comparison. Reuse that 22-class architecture and joint cross-entropy while matching the independent model's split, initialization source, float32 precision, batches, augmentation, optimizer, cosine schedule and selection rule. CBAM has 11,025,056 parameters. Treat this as a practical baseline comparison. It adapts the published-style architecture to V2. The V1 results require a separate reproduction protocol.

- [07a CBAM, seed 17](../../notebooks/07a_cbam22_seed17.ipynb) pairs with 04e.
- [07b CBAM, seed 41](../../notebooks/07b_cbam22_seed41.ipynb) pairs with 05c.
- [07c CBAM, seed 73](../../notebooks/07c_cbam22_seed73.ipynb) pairs with 06c.

Use separate private Kaggle sessions with the same MultiBoneX version, one GPU each and internet enabled. Save Version and Run All. Keep the full ZIP and executed notebook for each under the linked filename stem. No other inputs are needed. Jobs may run in parallel. All three launchers pin [revision 94b806a](https://github.com/nithoukhan1/MultiBoneX/commit/94b806a133c855c65a1f6a3564d5c28a1c781015). Local training-only fixtures and reload checks passed. All three runs have since been verified. See the [matched CBAM results](../matched_cbam/README.md).

Report independent minus CBAM by seed and as a paired mean using the same 11-region endpoint, family intervals and sensitivity checks. Preserve joint macro F1 and joint accuracy as secondary endpoints. Report the result even if CBAM wins. A positive result would motivate confirmation after a protocol freeze. If the reference is competitive, narrow claims to the controlled pooling comparison. Do not access the official test set or claim a novel architecture based on this validation exercise alone.

## Reproduce

Run from the study root with private V2 inputs, the original exports, verified 04e and 05c archives, the prior pooling table, ImageNet weights and CUDA.

~~~text
python scripts/audit_pilot.py --capacity
python scripts/compare_capacity.py
python scripts/capacity_checks.py
python scripts/build_matched_cbam.py
~~~

[Primary effects](effects.csv) · [Secondary averages](secondary.csv) · [Joint intervals](joint_intervals.csv) · [Regional results](regions.csv) · [Sensitivity](sensitivity.csv) · [Map swaps](swaps.csv) · [Masked borders](borders.csv). The comparison script generates comparison.png locally.
