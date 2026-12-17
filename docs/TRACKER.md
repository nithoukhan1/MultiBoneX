# Study tracker

Updated 17 December 2026. Owner: project researcher. Record dates, immutable evidence and outcomes for every change.

| Stage | Status | Evidence or completion condition |
|---|---|---|
| Local dataset audit | Completed in project review | Local releases enumerated and decoded; 21,717 V2 images matched supplied manifest. Repeat on Kaggle and archive the receipt. |
| Published work and novelty screen | Completed for planning | [Review](LITERATURE.md), including HAMIL-Net and ASH-MIL. Refresh before submission. |
| Framework and experiment design | Drafted | [Protocol](STUDY_PLAN.md). Freeze statistical settings, eligibility and hyperparameter budgets before formal experiments. |
| Repository operations | Documented | [Kaggle workflow and receipt schema](RUNBOOK.md). |
| Release and split audit | V2 verified | Fixed development split for all three training seeds. |
| Source implementation and smoke notebooks | Verified | Local training fixtures and Kaggle seed-17 validation replay completed. |
| Development pilot | 21 verified runs | [Phase 08 and four-model comparison](../results/wide/README.md). The official test set remains closed. |
| Full comparison | 72 additional verified runs, 93 total | [Phases 09–11 results and individual reports](../results/cross_backbone/README.md). All 131,472 new validation predictions replayed with unchanged top classes. |
| Phase 12 final feature grid | 12 verified runs, 105 total | [Results and intervals](../results/phase12/README.md). All 21,912 validation predictions replayed with unchanged winning classes. |
| Phase 13A exploratory control | 3/3 verified | [Uniform pooling](../results/phase13/README.md) gave 87.76% regional AUROC and 0.1591 Brier. |
| Phase 13B–E residual attention and ranking | 12/12 verified, 120 study fits total | [Results and intervals](../results/phase13/README.md). Pause training. Rehearse the evaluator on validation only. |
| Phase 13 review | Draft register checked | [Proposed analysis hierarchy](PHASE_13_REVIEW.md). No new training, protocol lock or official test scoring. |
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
| 09a_flat22_seed17 | Verified | EfficientNet-B3 Plain 22 classes / 17 | 75e944e | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8706, best epoch / run 13 / 20 |
| 09b_se22_seed17 | Verified | EfficientNet-B3 Added SE / 17 | 75e944e | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8672, best epoch / run 16 / 23 |
| 09c_binary_seed17 | Verified | EfficientNet-B3 Direct binary / 17 | 75e944e | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8601, best epoch / run 20 / 27 |
| 09d_uniform_seed17 | Verified | EfficientNet-B3 Uniform pooling / 17 | 75e944e | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8613, best epoch / run 13 / 20 |
| 10a_flat22_seed41 | Verified | EfficientNet-B3 Plain 22 classes / 41 | 75e944e | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8715, best epoch / run 9 / 16 |
| 10b_se22_seed41 | Verified | EfficientNet-B3 Added SE / 41 | 75e944e | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8782, best epoch / run 7 / 14 |
| 10c_binary_seed41 | Verified | EfficientNet-B3 Direct binary / 41 | 75e944e | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8650, best epoch / run 24 / 31 |
| 10d_uniform_seed41 | Verified | EfficientNet-B3 Uniform pooling / 41 | 75e944e | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8653, best epoch / run 24 / 31 |
| 10e_flat22_seed73 | Verified | EfficientNet-B3 Plain 22 classes / 73 | 75e944e | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8663, best epoch / run 12 / 19 |
| 10f_se22_seed73 | Verified | EfficientNet-B3 Added SE / 73 | 75e944e | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8616, best epoch / run 4 / 11 |
| 10g_binary_seed73 | Verified | EfficientNet-B3 Direct binary / 73 | 75e944e | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8704, best epoch / run 29 / 35 |
| 10h_uniform_seed73 | Verified | EfficientNet-B3 Uniform pooling / 73 | 75e944e | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8718, best epoch / run 11 / 18 |
| 11a01_densenet121_wide_seed17 | Verified | DenseNet-121 Wide shared / 17 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8612, best epoch / run 8 / 15 |
| 11a02_densenet121_independent_seed17 | Verified | DenseNet-121 Independent attention / 17 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8645, best epoch / run 11 / 18 |
| 11a03_densenet121_flat22_seed17 | Verified | DenseNet-121 Plain 22 classes / 17 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8691, best epoch / run 8 / 15 |
| 11a04_densenet121_se22_seed17 | Verified | DenseNet-121 Added SE / 17 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8709, best epoch / run 6 / 13 |
| 11a05_densenet121_cbam22_seed17 | Verified | DenseNet-121 CBAM / 17 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8621, best epoch / run 3 / 10 |
| 11a06_densenet121_wide_seed41 | Verified | DenseNet-121 Wide shared / 41 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8682, best epoch / run 19 / 26 |
| 11a07_densenet121_independent_seed41 | Verified | DenseNet-121 Independent attention / 41 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8644, best epoch / run 20 / 27 |
| 11a08_densenet121_flat22_seed41 | Verified | DenseNet-121 Plain 22 classes / 41 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8816, best epoch / run 9 / 16 |
| 11a09_densenet121_se22_seed41 | Verified | DenseNet-121 Added SE / 41 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8807, best epoch / run 15 / 22 |
| 11a10_densenet121_cbam22_seed41 | Verified | DenseNet-121 CBAM / 41 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8704, best epoch / run 8 / 15 |
| 11a11_densenet121_wide_seed73 | Verified | DenseNet-121 Wide shared / 73 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8642, best epoch / run 13 / 20 |
| 11a12_densenet121_independent_seed73 | Verified | DenseNet-121 Independent attention / 73 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8661, best epoch / run 8 / 15 |
| 11a13_densenet121_flat22_seed73 | Verified | DenseNet-121 Plain 22 classes / 73 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8797, best epoch / run 22 / 29 |
| 11a14_densenet121_se22_seed73 | Verified | DenseNet-121 Added SE / 73 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8756, best epoch / run 14 / 21 |
| 11a15_densenet121_cbam22_seed73 | Verified | DenseNet-121 CBAM / 73 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8656, best epoch / run 11 / 18 |
| 11b01_resnet50_wide_seed17 | Verified | ResNet-50 Wide shared / 17 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8421, best epoch / run 15 / 22 |
| 11b02_resnet50_independent_seed17 | Verified | ResNet-50 Independent attention / 17 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8512, best epoch / run 14 / 21 |
| 11b03_resnet50_flat22_seed17 | Verified | ResNet-50 Plain 22 classes / 17 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8745, best epoch / run 21 / 28 |
| 11b04_resnet50_se22_seed17 | Verified | ResNet-50 Added SE / 17 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8701, best epoch / run 16 / 23 |
| 11b05_resnet50_cbam22_seed17 | Verified | ResNet-50 CBAM / 17 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8762, best epoch / run 15 / 22 |
| 11b06_resnet50_wide_seed41 | Verified | ResNet-50 Wide shared / 41 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8344, best epoch / run 18 / 25 |
| 11b07_resnet50_independent_seed41 | Verified | ResNet-50 Independent attention / 41 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8457, best epoch / run 7 / 14 |
| 11b08_resnet50_flat22_seed41 | Verified | ResNet-50 Plain 22 classes / 41 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8641, best epoch / run 13 / 20 |
| 11b09_resnet50_se22_seed41 | Verified | ResNet-50 Added SE / 41 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8791, best epoch / run 25 / 32 |
| 11b10_resnet50_cbam22_seed41 | Verified | ResNet-50 CBAM / 41 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8642, best epoch / run 8 / 15 |
| 11b11_resnet50_wide_seed73 | Verified | ResNet-50 Wide shared / 73 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8403, best epoch / run 31 / 35 |
| 11b12_resnet50_independent_seed73 | Verified | ResNet-50 Independent attention / 73 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8568, best epoch / run 11 / 18 |
| 11b13_resnet50_flat22_seed73 | Verified | ResNet-50 Plain 22 classes / 73 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8692, best epoch / run 5 / 12 |
| 11b14_resnet50_se22_seed73 | Verified | ResNet-50 Added SE / 73 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8793, best epoch / run 25 / 32 |
| 11b15_resnet50_cbam22_seed73 | Verified | ResNet-50 CBAM / 73 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8681, best epoch / run 21 / 28 |
| 11c01_convnext_tiny_wide_seed17 | Verified | ConvNeXt-Tiny Wide shared / 17 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8526, best epoch / run 3 / 10 |
| 11c02_convnext_tiny_independent_seed17 | Verified | ConvNeXt-Tiny Independent attention / 17 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8584, best epoch / run 14 / 21 |
| 11c03_convnext_tiny_flat22_seed17 | Verified | ConvNeXt-Tiny Plain 22 classes / 17 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8741, best epoch / run 3 / 10 |
| 11c04_convnext_tiny_se22_seed17 | Verified | ConvNeXt-Tiny Added SE / 17 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8724, best epoch / run 3 / 10 |
| 11c05_convnext_tiny_cbam22_seed17 | Verified | ConvNeXt-Tiny CBAM / 17 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8767, best epoch / run 8 / 15 |
| 11c06_convnext_tiny_wide_seed41 | Verified | ConvNeXt-Tiny Wide shared / 41 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8649, best epoch / run 9 / 16 |
| 11c07_convnext_tiny_independent_seed41 | Verified | ConvNeXt-Tiny Independent attention / 41 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8741, best epoch / run 6 / 13 |
| 11c08_convnext_tiny_flat22_seed41 | Verified | ConvNeXt-Tiny Plain 22 classes / 41 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8824, best epoch / run 4 / 11 |
| 11c09_convnext_tiny_se22_seed41 | Verified | ConvNeXt-Tiny Added SE / 41 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8812, best epoch / run 3 / 10 |
| 11c10_convnext_tiny_cbam22_seed41 | Verified | ConvNeXt-Tiny CBAM / 41 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8788, best epoch / run 4 / 11 |
| 11c11_convnext_tiny_wide_seed73 | Verified | ConvNeXt-Tiny Wide shared / 73 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8533, best epoch / run 7 / 14 |
| 11c12_convnext_tiny_independent_seed73 | Verified | ConvNeXt-Tiny Independent attention / 73 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8678, best epoch / run 6 / 13 |
| 11c13_convnext_tiny_flat22_seed73 | Verified | ConvNeXt-Tiny Plain 22 classes / 73 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8838, best epoch / run 10 / 17 |
| 11c14_convnext_tiny_se22_seed73 | Verified | ConvNeXt-Tiny Added SE / 73 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8811, best epoch / run 7 / 14 |
| 11c15_convnext_tiny_cbam22_seed73 | Verified | ConvNeXt-Tiny CBAM / 73 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8885, best epoch / run 9 / 16 |
| 11d01_swin_t_wide_seed17 | Verified | Swin Transformer Tiny Wide shared / 17 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8709, best epoch / run 15 / 22 |
| 11d02_swin_t_independent_seed17 | Verified | Swin Transformer Tiny Independent attention / 17 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8754, best epoch / run 33 / 35 |
| 11d03_swin_t_flat22_seed17 | Verified | Swin Transformer Tiny Plain 22 classes / 17 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8722, best epoch / run 14 / 21 |
| 11d04_swin_t_se22_seed17 | Verified | Swin Transformer Tiny Added SE / 17 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8792, best epoch / run 12 / 19 |
| 11d05_swin_t_cbam22_seed17 | Verified | Swin Transformer Tiny CBAM / 17 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed, completion cell checked locally | Mean AUROC 0.8792, best epoch / run 16 / 23 |
| 11d06_swin_t_wide_seed41 | Verified | Swin Transformer Tiny Wide shared / 41 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8607, best epoch / run 7 / 14 |
| 11d07_swin_t_independent_seed41 | Verified | Swin Transformer Tiny Independent attention / 41 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8662, best epoch / run 5 / 12 |
| 11d08_swin_t_flat22_seed41 | Verified | Swin Transformer Tiny Plain 22 classes / 41 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8860, best epoch / run 6 / 13 |
| 11d09_swin_t_se22_seed41 | Verified | Swin Transformer Tiny Added SE / 41 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8726, best epoch / run 5 / 12 |
| 11d10_swin_t_cbam22_seed41 | Verified | Swin Transformer Tiny CBAM / 41 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8808, best epoch / run 4 / 11 |
| 11d11_swin_t_wide_seed73 | Verified | Swin Transformer Tiny Wide shared / 73 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8682, best epoch / run 9 / 16 |
| 11d12_swin_t_independent_seed73 | Verified | Swin Transformer Tiny Independent attention / 73 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8659, best epoch / run 10 / 17 |
| 11d13_swin_t_flat22_seed73 | Verified | Swin Transformer Tiny Plain 22 classes / 73 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8760, best epoch / run 6 / 13 |
| 11d14_swin_t_se22_seed73 | Verified | Swin Transformer Tiny Added SE / 73 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8748, best epoch / run 10 / 17 |
| 11d15_swin_t_cbam22_seed73 | Verified | Swin Transformer Tiny CBAM / 73 | 1a059ec | 7bea5dfc | URL pending | 1,826 predictions replayed | Mean AUROC 0.8870, best epoch / run 5 / 12 |
| 12a_seed17 | Verified | ConvNeXt-Tiny wide shared 7 × 7 / 17 | af83742 | 7bea5dfc | URL pending | 1,826 predictions replayed | Regional AUROC 0.8691 |
| 12a_seed41 | Verified | ConvNeXt-Tiny wide shared 7 × 7 / 41 | af83742 | 7bea5dfc | URL pending | 1,826 predictions replayed | Regional AUROC 0.8591 |
| 12a_seed73 | Verified | ConvNeXt-Tiny wide shared 7 × 7 / 73 | af83742 | 7bea5dfc | URL pending | 1,826 predictions replayed | Regional AUROC 0.8660 |
| 12b_seed17 | Verified | ConvNeXt-Tiny independent 7 × 7 / 17 | af83742 | 7bea5dfc | URL pending | 1,826 predictions replayed | Regional AUROC 0.8776 |
| 12b_seed41 | Verified | ConvNeXt-Tiny independent 7 × 7 / 41 | af83742 | 7bea5dfc | URL pending | 1,826 predictions replayed | Regional AUROC 0.8773 |
| 12b_seed73 | Verified | ConvNeXt-Tiny independent 7 × 7 / 73 | af83742 | 7bea5dfc | URL pending | 1,826 predictions replayed | Regional AUROC 0.8714 |
| 12c_seed17 | Verified | EfficientNet-B3 wide shared 7 × 7 / 17 | af83742 | 7bea5dfc | URL pending | 1,826 predictions replayed | Regional AUROC 0.8741 |
| 12c_seed41 | Verified | EfficientNet-B3 wide shared 7 × 7 / 41 | af83742 | 7bea5dfc | URL pending | 1,826 predictions replayed | Regional AUROC 0.8710 |
| 12c_seed73 | Verified | EfficientNet-B3 wide shared 7 × 7 / 73 | af83742 | 7bea5dfc | URL pending | 1,826 predictions replayed | Regional AUROC 0.8598 |
| 12d_seed17 | Verified | EfficientNet-B3 independent 7 × 7 / 17 | af83742 | 7bea5dfc | URL pending | 1,826 predictions replayed | Regional AUROC 0.8704 |
| 12d_seed41 | Verified | EfficientNet-B3 independent 7 × 7 / 41 | af83742 | 7bea5dfc | URL pending | 1,826 predictions replayed | Regional AUROC 0.8669 |
| 12d_seed73 | Verified | EfficientNet-B3 independent 7 × 7 / 73 | af83742 | 7bea5dfc | URL pending | 1,826 predictions replayed | Regional AUROC 0.8690 |
| 13a_seed17 | Verified | ConvNeXt-Tiny uniform 7 × 7 / 17 | 2cbca71 | 7bea5dfc | Link unavailable | Archive and replay verified | [Validation](../results/phase13/details.md) |
| 13a_seed41 | Verified | ConvNeXt-Tiny uniform 7 × 7 / 41 | 2cbca71 | 7bea5dfc | Link unavailable | Archive and replay verified | [Validation](../results/phase13/details.md) |
| 13a_seed73 | Verified | ConvNeXt-Tiny uniform 7 × 7 / 73 | 2cbca71 | 7bea5dfc | Link unavailable | Archive and replay verified | [Validation](../results/phase13/details.md) |
| 13b_seed17 | Verified | ConvNeXt-Tiny Residual attention / 17 | ee9d971 | 7bea5dfc | Link unavailable | Archive and replay verified | [Validation](../results/phase13/details.md) |
| 13b_seed41 | Verified | ConvNeXt-Tiny Residual attention / 41 | ee9d971 | 7bea5dfc | Link unavailable | Archive and replay verified | [Validation](../results/phase13/details.md) |
| 13b_seed73 | Verified | ConvNeXt-Tiny Residual attention / 73 | ee9d971 | 7bea5dfc | Link unavailable | Archive and replay verified | [Validation](../results/phase13/details.md) |
| 13c_seed17 | Verified | ConvNeXt-Tiny Ordinary ranking / 17 | ee9d971 | 7bea5dfc | Link unavailable | Archive and replay verified | [Validation](../results/phase13/details.md) |
| 13c_seed41 | Verified | ConvNeXt-Tiny Ordinary ranking / 41 | ee9d971 | 7bea5dfc | Link unavailable | Archive and replay verified | [Validation](../results/phase13/details.md) |
| 13c_seed73 | Verified | ConvNeXt-Tiny Ordinary ranking / 73 | ee9d971 | 7bea5dfc | Link unavailable | Archive and replay verified | [Validation](../results/phase13/details.md) |
| 13d_seed17 | Verified | ConvNeXt-Tiny Uniform-reference ranking / 17 | ee9d971 | 7bea5dfc | Link unavailable | Archive and replay verified | [Validation](../results/phase13/details.md) |
| 13d_seed41 | Verified | ConvNeXt-Tiny Uniform-reference ranking / 41 | ee9d971 | 7bea5dfc | Link unavailable | Archive and replay verified | [Validation](../results/phase13/details.md) |
| 13d_seed73 | Verified | ConvNeXt-Tiny Uniform-reference ranking / 73 | ee9d971 | 7bea5dfc | Link unavailable | Archive and replay verified | [Validation](../results/phase13/details.md) |
| 13e_seed17 | Verified | ConvNeXt-Tiny Dual-reference ranking / 17 | ee9d971 | 7bea5dfc | Link unavailable | Archive and replay verified | [Validation](../results/phase13/details.md) |
| 13e_seed41 | Verified | ConvNeXt-Tiny Dual-reference ranking / 41 | ee9d971 | 7bea5dfc | Link unavailable | Archive and replay verified | [Validation](../results/phase13/details.md) |
| 13e_seed73 | Verified | ConvNeXt-Tiny Dual-reference ranking / 73 | ee9d971 | 7bea5dfc | Link unavailable | Archive and replay verified | [Validation](../results/phase13/details.md) |

## Decision log

- 2026-12-17 — Verified all 15 [Phase 13 fits](../results/phase13/README.md). All 27,390 replayed winning classes matched. Dual-reference ranking trailed independent attention on macro F1 and accuracy. No official test scoring.

- 2026-12-17 — Phase 13A prepared for a single Kaggle version. Uniform pooling applies from initialization through inference. All seed fixtures passed. The official test remains closed.

- 2026-12-17 — [Phase 12](../results/phase12/README.md) verified. The final grid helped ConvNeXt-Tiny independent attention on joint classification. EfficientNet-B3 declined on all three seeds. Keep regional AUROC primary and stop expanding the architecture search. Drafted a 51-checkpoint review list.

- 2026-12-17 — Prepared four Phase 12 Kaggle notebooks. Each checks seed 17 and automatically trains seeds 41 and 73 separately. Code pinned to af83742. No official test scoring.

- 2026-12-17 — [All 72 exports verified](../results/cross_backbone/README.md). The independent model improved mean regional AUROC by 0.84 percentage points over wide sharing and trailed plain classification by 0.92 across five backbones. [Phase 12 feature-stage experiment](PHASE_12_DECISION.md) proposed. No new training or official test evaluation.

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
