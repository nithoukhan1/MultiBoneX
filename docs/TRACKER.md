# Study tracker

Updated 13 December 2026. Owner: project researcher. Record dates, immutable evidence and outcomes for every change.

| Stage | Status | Evidence or completion condition |
|---|---|---|
| Local dataset audit | Completed in project review | Local releases enumerated and decoded; 21,717 V2 images matched supplied manifest. Repeat on Kaggle and archive the receipt. |
| Published work and novelty screen | Completed for planning | [Review](LITERATURE.md), including HAMIL-Net and ASH-MIL. Refresh before submission. |
| Framework and experiment design | Drafted | [Protocol](STUDY_PLAN.md). Freeze statistical settings, eligibility and hyperparameter budgets before formal experiments. |
| Repository operations | Documented | [Kaggle workflow and receipt schema](RUNBOOK.md). |
| Kaggle release verification and split audit | Planned | Dataset version, path/hash comparison, near-duplicate decisions, group-aware split manifest. |
| Source implementation and smoke notebooks | Planned | Unit checks, numerical tests, tiny-batch overfit, checkpoint parity and run packaging. |
| Three-arm development pilot | Planned | Matched B4/B5/P runs; document pilot decision. |
| Nearest-design control and full comparison | Planned | Seven baselines including B7 plus the proposed model. Archive 24 main fits at three seeds, including every trained checkpoint locally. See the [protocol supplement](PROTOCOL_SUPPLEMENT.md). |
| Ablations and sensitivity analyses | Planned | Region intervention, routing, capacity, encoding and duplicate analyses. |
| Freeze and internal test | Planned | Dated freeze and locked prediction files. |
| External evaluation | Optional, no eligible cohort selected | GRAZPEDWRI-DX excluded due to reported overlap. Evaluate another cohort only after verifying independence and endpoint compatibility. |
| Figures, manuscript, submission checks | Planned | Rebuild figures and metrics; complete reporting checklist and verify venue eligibility. |

## Experiment ledger

No model training or Kaggle execution has been performed for this proposal. Add one row per attempt and link a full receipt using the schema in RUNBOOK.md.

| Run ID | Stage | Model / seed | Code SHA / config | Split SHA | Kaggle saved version | Verified artifacts | Outcome |
|---|---|---|---|---|---|---|---|
| PREFLIGHT-01 | Planned | Inventory | Pending | Pending | Pending | Pending | Awaiting implementation |

## Decision log

- 2026-12-13: Use source-derived status as primary label and native V2 resolution. Matched P versus B5 is the primary comparison. Budget estimates, seeds and thresholds are planning choices awaiting pre-run freeze.
- 2026-12-13: Use pre-pooling anatomy conditioning as the candidate contribution. Treat single-image status classification, externally labeled wrist fracture transfer and any future localization evaluation as distinct endpoints.
