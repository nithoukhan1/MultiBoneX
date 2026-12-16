# Study tracker

Updated 16 December 2026. Owner: project researcher. Record dates, immutable evidence and outcomes for every change.

| Stage | Status | Evidence or completion condition |
|---|---|---|
| Local dataset audit | Completed in project review | Local releases enumerated and decoded; 21,717 V2 images matched supplied manifest. Repeat on Kaggle and archive the receipt. |
| Published work and novelty screen | Completed for planning | [Review](LITERATURE.md), including HAMIL-Net and ASH-MIL. Refresh before submission. |
| Framework and experiment design | Drafted | [Protocol](STUDY_PLAN.md). Freeze statistical settings, eligibility and hyperparameter budgets before formal experiments. |
| Repository operations | Documented | [Kaggle workflow and receipt schema](RUNBOOK.md). |
| Release and split audit | V2 verified | Fixed development split for all three training seeds. |
| Source implementation and smoke notebooks | Verified | Local training fixtures and Kaggle seed-17 validation replay completed. |
| Development pilot | 21 verified runs | [Phase 08 and four-model comparison](../results/wide/README.md). The official test set remains closed. |
| Full comparison | Phases 10 and 11 prepared | [Phase 09](PHASE_09.md) exports pending verification. [Next 68 launchers and order](PHASE_10_11.md) ready. No new full runs started. |
| Ablations and sensitivity analyses | In progress | Map reassignment, parameter-matched pooling, masked borders and validation family checks completed. |
| Freeze and internal test | Proposed | [Review eligibility, checkpoints and decision rule](CONFIRMATION_PLAN.md) before locking the evaluator. |
| External evaluation | Optional, no eligible cohort selected | GRAZPEDWRI-DX excluded due to reported overlap. Evaluate another cohort only after verifying independence and endpoint compatibility. |
| Figures, manuscript, submission checks | Planned | Rebuild figures and metrics; complete reporting checklist and verify venue eligibility. |

## Experiment ledger

Eleven seed-17, six seed-41 and four seed-73 Kaggle runs have passed validation replay. Saved version URLs remain pending. Add one row per attempt and link a full receipt using the schema in RUNBOOK.md.

| Run ID | Stage | Model / seed | Code SHA / config | Split SHA | Kaggle saved version | Verified artifacts | Outcome |
|---|---|---|---|---|---|---|---|
| DEV-CBAM22 | Verified | 03a_cbam22 / 17 | f8e09c3 | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8780, best epoch / run 7 / 14 |
| DEV-FLAT22 | Verified | 03b_flat22 / 17 | f8e09c3 | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8755, best epoch / run 22 / 29 |
| DEV-BINARY | Verified | 03c_binary / 17 | f8e09c3 | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8662, best epoch / run 24 / 31 |
| 04a_late | Verified | late / 17 | 4f0def3 | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8538, best epoch / run 11 / 18 |
| 04b_early | Verified | early / 17 | 4f0def3 | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8587, best epoch / run 12 / 19 |
| 04c_late_rank | Verified | late_rank / 17 | 4f0def3 | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8616, best epoch / run 12 / 19 |
| 04d_early_rank | Verified | early_rank / 17 | 4f0def3 | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8596, best epoch / run 18 / 25 |
| 04e_independent | Verified | independent / 17 | 4f0def3 | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8733, best epoch / run 16 / 23 |
| 05a_late_seed41 | Verified | late / 41 | 4f0def3 | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8712, best epoch / run 24 / 31 |
| 05b_early_seed41 | Verified | early / 41 | 4f0def3 | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8669, best epoch / run 7 / 14 |
| 05c_independent_seed41 | Verified | independent / 41 | 4f0def3 | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8731, best epoch / run 19 / 26 |
| 06a_shared_seed17 | Verified | shared / 17 | 2c7e7fa | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8582, best epoch / run 10 / 17 |
| 06b_shared_seed41 | Verified | shared / 41 | 2c7e7fa | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8688, best epoch / run 25 / 32 |
| 06c_independent_seed73 | Verified | independent / 73 | 2c7e7fa | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8798, best epoch / run 25 / 32 |
| 06d_shared_seed73 | Verified | shared / 73 | 2c7e7fa | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8637, best epoch / run 12 / 19 |
| 07a_cbam22_seed17 | Verified | CBAM 22 classes / 17 | 94b806a | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8759, best epoch / run 15 / 22 |
| 07b_setup_01 | Stopped before training | CBAM 22 classes / 41 | 94b806a | 7bea5dfc | URL pending | User traceback | Fixed train_val path unavailable. Attachment status unknown. |
| 07b_cbam22_seed41 | Verified | CBAM 22 classes / 41 | 94b806a | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8765, best epoch / run 10 / 17 |
| 07c_cbam22_seed73 | Verified | CBAM 22 classes / 73 | 94b806a | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8677, best epoch / run 14 / 21 |
| 08a_wide_seed17 | Verified | Wide shared attention / 17 | 795ee45 | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8592, best epoch / run 10 / 17 |
| 08b_wide_seed41 | Verified | Wide shared attention / 41 | 795ee45 | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8561, best epoch / run 15 / 22 |
| 08c_wide_seed73 | Verified | Wide shared attention / 73 | 795ee45 | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8604, best epoch / run 22 / 29 |
| 09a_flat22_seed17 | Ready | Plain 22 classes / 17 | 75e944e | 7bea5dfc | Pending | Training-only GPU checks and reload passed | Awaiting Kaggle |
| 09b_se22_seed17 | Ready | Added Squeeze-and-Excitation / 17 | 75e944e | 7bea5dfc | Pending | Training-only GPU checks and reload passed | Awaiting Kaggle |
| 09c_binary_seed17 | Ready | Direct binary / 17 | 75e944e | 7bea5dfc | Pending | Training-only GPU checks and reload passed | Awaiting Kaggle |
| 09d_uniform_seed17 | Ready | Hierarchical uniform pooling / 17 | 75e944e | 7bea5dfc | Pending | Training-only GPU checks and reload passed | Awaiting Kaggle |

## Decision log

- 2026-12-16 — Prepared eight matched EfficientNet-B3 repeats and sixty cross-backbone launchers. Review returned Phase 09 jobs before launching. [Phase 10 run list](../notebooks/phase10/runs.csv) and [Phase 11 run list](../notebooks/phase11/runs.csv) record the pinned source, parameters, seed and export names.

- 2026-12-16 — [Split audit and proposed next experiments](../results/split_policy/README.md) traced 875 unprefixed exclusions to 538 direct and 337 indirect similarity links. Consider separate full-release refits after model selection. No new training or test scoring. The confirmation draft remains open.

- 2026-12-16 — Independent regional attention exceeded wide sharing by 1.68 points (paired 95% validation interval +0.51 to +2.96). The two shared controls support further study. The CBAM advantage remains inconclusive. Stop pilot training and review the proposed confirmation plan before accessing the holdout.

- 2026-12-16 — Independent attention minus matched CBAM averaged +0.20 points (95% validation interval −1.26 to +1.77). No clear overall winner. Limit the claim to the averaged-map comparison and check a wide shared scorer. Keep the test set sealed.

- 2026-12-16 — Independent attention gained 1.18 AUROC points over matched shared attention on average. Without ankle and foot the gain was 0.44. Compare the existing CBAM 22-class model using matched training on three seeds. Keep all regions and defer test access.

- 2026-12-16 — Independent attention led on both training seeds, with uncertain gains. Swapping maps cost 8.91 points on seed 41. Test a trained shared mean map using the same 11 scorers on seeds 17, 41 and 73.

- 2026-12-16 — The early conditioning advantage reversed on seed 41. Two-seed mean +0.03 points. Pause expansion. Repeat independent attention and the exploratory map swaps on seed 41. Preserve the primary endpoint and sealed test set.

- 2026-12-15 — Keep the 35-epoch limit and patience seven for the primary replication. The test set remains closed.

- 2026-12-13: Use source-derived status as primary label and native V2 resolution. Matched P versus B5 is the primary comparison. Budget estimates, seeds and thresholds are planning choices awaiting pre-run freeze.
- 2026-12-13: Use pre-pooling anatomy conditioning as the candidate contribution. Treat single-image status classification, externally labeled wrist fracture transfer and any future localization evaluation as distinct endpoints.
