# Study tracker

Updated 15 December 2026. Owner: project researcher. Record dates, immutable evidence and outcomes for every change.

| Stage | Status | Evidence or completion condition |
|---|---|---|
| Local dataset audit | Completed in project review | Local releases enumerated and decoded; 21,717 V2 images matched supplied manifest. Repeat on Kaggle and archive the receipt. |
| Published work and novelty screen | Completed for planning | [Review](LITERATURE.md), including HAMIL-Net and ASH-MIL. Refresh before submission. |
| Framework and experiment design | Drafted | [Protocol](STUDY_PLAN.md). Freeze statistical settings, eligibility and hyperparameter budgets before formal experiments. |
| Repository operations | Documented | [Kaggle workflow and receipt schema](RUNBOOK.md). |
| Release and split audit | V2 verified | Fixed development split for both training seeds. |
| Source implementation and smoke notebooks | Verified | Local training fixtures and Kaggle seed-17 validation replay completed. |
| Development pilot | Seed 17 verified | [Results and seed-41 replication](../results/pilot_seed17/README.md). |
| Full comparison | Conditional | Review replication before expanding. |
| Ablations and sensitivity analyses | Planned | Region intervention, routing, capacity, encoding and duplicate analyses. |
| Freeze and internal test | Planned | Dated freeze and locked prediction files. |
| External evaluation | Optional, no eligible cohort selected | GRAZPEDWRI-DX excluded due to reported overlap. Evaluate another cohort only after verifying independence and endpoint compatibility. |
| Figures, manuscript, submission checks | Planned | Rebuild figures and metrics; complete reporting checklist and verify venue eligibility. |

## Experiment ledger

Eight seed-17 Kaggle runs have passed validation replay. Saved version URLs remain pending. Add one row per attempt and link a full receipt using the schema in RUNBOOK.md.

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
| 05a_late_seed41 | Ready | late / 41 | 4f0def3 | 7bea5dfc | Pending | Local training fixture passed | Awaiting Kaggle |
| 05b_early_seed41 | Ready | early / 41 | 4f0def3 | 7bea5dfc | Pending | Local training fixture passed | Awaiting Kaggle |

## Decision log

- 2026-12-15 — Keep the 35-epoch limit and patience seven for the primary replication. The test set remains closed.

- 2026-12-13: Use source-derived status as primary label and native V2 resolution. Matched P versus B5 is the primary comparison. Budget estimates, seeds and thresholds are planning choices awaiting pre-run freeze.
- 2026-12-13: Use pre-pooling anatomy conditioning as the candidate contribution. Treat single-image status classification, externally labeled wrist fracture transfer and any future localization evaluation as distinct endpoints.
