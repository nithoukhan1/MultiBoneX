# Does anatomy before pooling improve status discrimination?

**16 December 2026. The initial gain did not replicate.** The two-seed mean difference is +0.03 percentage points, below the +2 point development target. Pause expansion of the proposed early-conditioning and ranking architecture. See the [completed independent attention comparison and next steps](../independent_attention/README.md).

## Matched validation comparison

Both models predict anatomy and positive/negative status. In the early model each candidate anatomy can change how local features are pooled. In the late model the same pooled features go to every candidate. Both use the candidate anatomy in the final classifier and neither uses ranking loss here. Higher AUROC is better.

| Training seed | Late AUROC | Early AUROC | Early minus late, percentage points | Paired 95% interval, points |
|---|---:|---:|---:|---:|
| 17 | 0.8538 | 0.8587 | +0.49 | -1.18 to +2.07 |
| 41 | 0.8712 | 0.8669 | -0.43 | -1.73 to +0.77 |
| Mean | 0.8625 | 0.8628 | +0.03 | -0.96 to +0.95 |

The primary score averages the within-region status AUROCs equally over 11 regions. Each seed uses the same 7,306 training and 1,826 validation images. Repeated training does not provide an independent cohort. The official test set remains sealed. The status endpoint follows the dataset labels.

Every bootstrap draw resampled the same 1,547 supplied image families with replacement across all four checkpoints. We recomputed all regional AUROCs and averaged the two paired seed differences within each draw. We retained the first 3,000 valid draws. Three of 3,200 generated draws lacked both statuses in at least one region and were discarded. The percentile intervals describe validation sampling uncertainty conditional on these selected checkpoints. They exclude retraining and checkpoint-selection variability. Family groups do not establish patient independence. Equivalence has not been tested.

## Seed 41 verification

| Model | Best / stopped epoch | Joint accuracy | Joint macro F1 | Sensitivity | Specificity | Brier score |
|---|---:|---:|---:|---:|---:|---:|
| Late | 24 / 31 | 76.12% | 73.93% | 75.31% | 80.13% | 0.1972 |
| Early | 7 / 14 | 77.22% | 75.51% | 77.21% | 80.13% | 0.1655 |

The two Kaggle exports matched the pinned training revision, source cells, split, initialization, pairing schedule, cosine decay and stopping rule. The two models each have 10,762,132 parameters. Recomputed metrics matched the reports. Local replay of both best checkpoints yielded zero changes to the winning joint class and a maximum absolute probability difference below 0.000004. The archived last checkpoints passed checksum verification. Version URLs remain pending.

At separately selected validation thresholds (late 0.05882, early 0.27752), both models had 185 false positives and early conditioning yielded 17 additional true positives. These are same-split estimates optimized for at least 80% specificity. Both seeds favored early conditioning on joint macro F1 and Brier score (lower is better). These secondary patterns warrant separate investigation and do not change the primary endpoint. On seed 41 the early model made 397 status-only, 16 anatomy-only and 3 combined errors using the 22-class winner. Most errors still concern status.

The two-seed estimate ranges from -0.20 to +0.51 points when dropping each region in turn. The largest negative regional difference was at the ankle (-4.82 points, 37 images). Finger showed +2.35 points on 287 images. Keep all regions in the primary analysis.

## Exploratory attention intervention

After seeing the replication outcome, we used frozen models to test whether the specific attention map assigned to a region matters. For every image, we cyclically reassigned the 11 maps in all ten nonidentity shifts. Each region used each other region's map once. Only the spatial weights changed. The anatomy predictor, candidate embedding at the status classifier and all learned parameters stayed fixed. The table averages AUROCs across shifts. We also applied the mean of all 11 spatial maps to every candidate.

| Model | Seed | Original AUROC | Mean swapped AUROC | Shared mean map AUROC | Original minus swapped, points |
|---|---:|---:|---:|---:|---:|
| Late, shared map control | 17 | 0.8538 | 0.8538 | 0.8538 | 0.00 |
| Early, conditioned map | 17 | 0.8587 | 0.8576 | 0.8579 | +0.11 |
| Early, conditioned map | 41 | 0.8669 | 0.8671 | 0.8670 | -0.02 |
| Independent regional attention | 17 | 0.8733 | 0.7572 | 0.8141 | +11.61 |

The early model retained similar discrimination after reassignment. The independent regional scorers were much more sensitive. This can reflect specialization or reliance on an unexpected input distribution when maps are swapped. It does not establish accurate lesion localization or superior unmodified performance. The independent model also has 81,152 additional parameters.

## Original follow-up plan, now completed

Run [independent regional attention, seed 41](../../notebooks/05c_independent_seed41.ipynb) once in a private Kaggle session. Use the same MultiBoneX version, one T4, internet enabled and Save Version with Run All. The launcher passed syntax, pinned code hash and local training-only checks. The full run passed verification on 16 December. Save the executed notebook and ZIP under the launcher name. No prior checkpoints or BoneFract files are required.

Compare original validation AUROC against both matched seed-41 models first. Repeat the same ten swaps and shared-map analysis. Report both seeds even if the direction reverses. A large swap effect alone does not establish a performance gain. If the advantage repeats, prioritize a capacity-matched control and seed 73 before larger experiments. Defer the 100-epoch sensitivity study.

## Reproduce

From the project study directory with private inputs, a CUDA installation and verified [seed-17 archives](../pilot_seed17/README.md), run

~~~text
python scripts/audit_pilot.py --seed 41
python scripts/compare_replication.py
python scripts/check_pooling.py
~~~

To include the completed independent run, add `--include-independent` to the audit command and rerun the pooling check. See [model metrics](models.csv), [paired effects](effects.csv), [regional estimates](regions.csv) and [intervention results](pooling.csv). The comparison script also renders replication.png locally. Individual predictions, checkpoints, ZIP files and executed notebooks remain private.
