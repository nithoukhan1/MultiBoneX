# Phase 4 • Matched anatomy and ranking pilot

Use the [verified baseline results](../results/baselines_seed17/README.md) as context. All five seed-17 runs passed verification. See the [pilot results](../results/pilot_seed17/README.md) and [completed seed-41 pair and next run](../results/replication_seed41/README.md). The instructions below describe the original runs. Each starts independently from the same ImageNet initialization. All launchers pin [revision 4f0def3](https://github.com/nithoukhan1/MultiBoneX/commit/4f0def350310983712d33b7bb831a90a20bbb54b).

## First comparison

Run [04a late anatomy](../notebooks/04a_late.ipynb) and [04b early anatomy](../notebooks/04b_early.ipynb) first. Use two separate private Kaggle notebooks. The jobs can run in parallel. Attach only the same MultiBoneX version used for 03. Choose one T4 per job, enable internet for GitHub and ImageNet weights, and use Save Version and Run All. Start each in a fresh session. No 03 checkpoints, prior outputs or BoneFract files are needed.

Both models use a shared B3 encoder, 11-way global anatomy predictor, local features at stride 16, 128-dimensional projections and a common nonlinear status classifier. The late model uses a single shared attention distribution with the mean region embedding as a common offset. The early model uses the candidate's embedding in the scorer. Both classifiers have the same candidate embedding at decision time. The above design holds the number of parameters fixed. Test whether earlier conditioning increases the 11-region mean validation AUROC. The score used at inference sums joint positive probability over all possible regions.

## Ranking and closest control

- [04c late anatomy and ranking](../notebooks/04c_late_rank.ipynb) and [04d early anatomy and ranking](../notebooks/04d_early_rank.ipynb) add 0.10 times the same-region softplus ranking term. The interaction is the ranking gain under early conditioning minus the ranking gain under late conditioning. Evaluate the two individual gains as well.
- [04e independent regional scorers](../notebooks/04e_independent.ipynb) uses eleven independently parameterized tanh scoring functions. All 11 candidates are scored. Compare it to early conditioning without ranking, with attention to parameter count. It is a single-view control inspired by regional pooling, not a reproduction of the multi-view MURA Fusion code.

## What stays the same

- Same release and development split, 7,306 training images and 1,826 validation images. All official test images remain sealed. Seed 17. Physical batch 32. Cosine decay, AdamW at 0.0001 and weight decay 0.0001. Up to 35 epochs with patience seven. Model selection uses the mean of the eleven within-region AUROCs.
- Matched schedules use 3,094 disjoint opposite-status pairs per epoch and 1,118 remaining individual images. Every training case appears exactly once. No pair crosses a physical batch or uses the same supplied family on both sides. The 35 schedules were checked locally. Compare plan_sha256 in history.json at each corresponding epoch. The diagnostic rank term is logged in all runs, with coefficient zero for 04a, 04b and 04e.
- Local half-precision tests produced nonfinite activations in a late EfficientNet block. All 04 runs therefore use float32. This can increase training time and memory. The 03 baselines used mixed precision and ordinary batching. Attribute the mechanism using matched comparisons within 04. Differences from 03 alone cannot identify a causal effect.
- All five variants passed local pretrained, training-only fixture checks with batch 32 and checkpoint reload. Early conditioning with ranking also passed a stop and resume test. Local fixtures do not establish validation performance or full-run stability.

## Handoff

Keep the full private ZIP, executed notebook and saved version link for each arm. Verify that the last line group includes VERIFIED PILOT RUN. The model folder should include best.pt, last.pt, config.json, history.json, metrics.json, validation_predictions.csv and checksums.json. Do not overwrite the previous baselines. Record unsuccessful attempts separately.

Review matched results before expanding to the next seed. The proposed planning benchmark is +0.02 for early versus late conditioning without ranking. Report uncertainty and influence of small regions. Repeat the primary comparison with seed 41 before deciding whether to scale up. Wrist is a diagnostic subgroup. Do not switch the primary endpoint to wrist or alter the test protocol in response to these results.
