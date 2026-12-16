# Independent regional attention on MultiBoneX V2

16 December 2026. **Independent attention ranked first among the three matched approaches on both seeds. The advantage is uncertain.** Reliance on the assignment of spatial maps replicated more clearly. Test the same parameter count with a shared map before proposing a new architecture. The initial early-versus-late hypothesis remains [unsupported on the primary endpoint](../replication_seed41/README.md).

## Verification of 05c

The submitted notebook matched the launcher. The archive passed CRC and artifact digest checks. The training revision was [4f0def3](https://github.com/nithoukhan1/MultiBoneX/commit/4f0def350310983712d33b7bb831a90a20bbb54b). All three seed-41 jobs matched on the split, schedule, 3,094 disjoint pairs per epoch, float32 precision and zero ranking weight. Validation metrics were recomputed. Replaying the 05c best checkpoint locally on 1,826 images produced zero changes to winning joint labels and maximum absolute probability deviation 0.00000266 or less. The original ZIP, executed notebook, best and last weights, predictions and audit receipt are private. Saved version URL pending.

05c peaked at epoch 19 and stopped at 26 after seven checks without improvement. It ran for 37.4 minutes on a T4. Overall binary AUROC was 0.8701, average precision 0.8803, joint 22-class accuracy 77.82%, joint macro F1 75.77%, anatomy accuracy 98.96% and Brier score 0.1832. A threshold of 0.10416 chosen on these validation cases yielded 698 true positives, 197 false negatives, 745 true negatives and 186 false positives. This operating point was fitted on validation. The joint winner made 386 status-only, 16 region-only and 3 combined errors.

## Paired validation results

Mean AUROC gives equal weight to positive versus negative discrimination within each of the 11 regions. The target follows the release's status labels. The same split contains 7,306 training and 1,826 validation images. The official test set remains sealed.

| Model | Seed 17 | Seed 41 | Mean |
|---|---:|---:|---:|
| Late conditioning | 0.8538 | 0.8712 | 0.8625 |
| Early conditioning | 0.8587 | 0.8669 | 0.8628 |
| Independent regional scorers | 0.8733 | 0.8731 | 0.8732 |

| Independent minus comparator | Seed 17, points | Seed 41, points | Mean, points | Descriptive 95% interval for mean |
|---|---:|---:|---:|---:|
| Late | +1.95 | +0.19 | +1.07 | -0.17 to +2.40 |
| Early | +1.46 | +0.62 | +1.04 | -0.15 to +2.31 |

For each of 3,000 valid paired bootstrap draws we used the same resampled image families across six models. We recomputed all regional AUROCs then averaged paired effects across the two seeds. Three of 3,200 generated draws lacked both statuses in every region required for the statistic and were skipped. The intervals reflect sampling uncertainty on this split conditional on selected checkpoints. They omit training variability and selection effects. The 1,547 supplied families may not correspond to distinct patients. This analysis is exploratory. The earlier CBAM baseline scored 0.8780 on seed 17 under different batching and precision, so the current results do not establish overall superiority.

Ankle (37 images) and foot (27) contribute +5.99 and +4.26 points respectively against early conditioning. In a post-hoc sensitivity check omitting both, the mean gain falls to +0.13 against early and +0.58 against late. Excluding any single region leaves +0.54 to +1.33 against early and +0.64 to +1.33 against late. Keep the original 11-region endpoint.

## What changes when we swap maps?

We reassigned spatial maps by each of ten nonzero cyclic shifts. This keeps the anatomy predictor, status classifier and candidate embeddings fixed. Each candidate receives every other map exactly once. The last column uses the average normalized map at inference only.

| Frozen model | Original AUROC | Mean swapped AUROC | Loss, points | Mean map AUROC |
|---|---:|---:|---:|---:|
| Independent, seed 17 | 0.8733 | 0.7572 | 11.61 | 0.8141 |
| Independent, seed 41 | 0.8731 | 0.7840 | 8.91 | 0.8353 |
| Early, seed 17 | 0.8587 | 0.8576 | 0.11 | 0.8579 |
| Early, seed 41 | 0.8669 | 0.8671 | -0.02 | 0.8670 |

All ten swaps reduced independent attention AUROC on each seed. This supports dependence on map assignment. The swaps can also produce inputs unfamiliar to the classifier. They cannot show where a lesion is or how well a model would learn with a shared map throughout training.

## Phase 06 plan, recorded before results

Train the same 11 scoring networks in both arms. Independent attention uses one normalized map per candidate. The shared control averages all 11 normalized maps and gives every candidate the same average during training and inference. Both retain the same candidate embedding in the final classifier and have 10,843,284 trainable parameters. The control matches parameter count and starting weights. Sharing changes how gradients reach each scorer and can change spatial sharpness. It does not isolate every difference in optimization.

| Run | Purpose | Comparison |
|---|---|---|
| [06a shared, seed 17](../../notebooks/06a_shared_seed17.ipynb) | Train shared control | Existing 04e independent |
| [06b shared, seed 41](../../notebooks/06b_shared_seed41.ipynb) | Train shared control | Existing 05c independent |
| [06c independent, seed 73](../../notebooks/06c_independent_seed73.ipynb) | Third training seed | New 06d shared |
| [06d shared, seed 73](../../notebooks/06d_shared_seed73.ipynb) | Third matched control | New 06c independent |

Run 06a and 06b first, then 06c and 06d. The four jobs are independent. Use a fresh private Kaggle notebook per run, one GPU, internet enabled, the same MultiBoneX input as 05c and Save Version with Run All. No previous checkpoints or external input required. Keep ZIP and executed notebook under each launcher name. All four runs have since been verified. See [the three-seed results](../capacity/README.md). All notebooks pin [revision 2c7e7fa](https://github.com/nithoukhan1/MultiBoneX/commit/2c7e7fa787e5ed41b74e7954d9ac00492d2923df). It adds the shared option and retains the existing independent computation.

For this follow-up, report independent minus shared in mean regional validation AUROC at seeds 17, 41 and 73 with equal seed weighting, family-paired intervals, joint macro F1, Brier score and regional sensitivity analyses. Retain 35 epochs, patience seven and the original split. Report all three seeds irrespective of direction. A result driven by a small subgroup or inconsistent across seeds would weaken a general regional-specialization claim. Keep this exploratory question separate from the original early-versus-late comparison. Defer full-scale training and any test access.

## Reproduction

With private source outputs and the seed-17 archives available, run these commands from the study root on a CUDA machine.

~~~text
python scripts/audit_pilot.py --seed 41 --include-independent
python scripts/check_pooling.py
python scripts/compare_independent.py
python scripts/test_capacity.py
python scripts/build_capacity.py
~~~

[Model table](models.csv) · [Paired differences](effects.csv) · [Region estimates](regions.csv) · [Interventions](../replication_seed41/pooling.csv). The comparison script renders comparison.png locally.
