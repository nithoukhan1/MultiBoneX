# Phase 13 · Does anatomical attention add useful information?

All 15 runs are verified. See the [validation results and decision](../results/phase13/README.md). The following instructions document the original workflow. The [confirmation register](PHASE_13_REVIEW.md) remains a draft and the official test stays closed.

## Launch guide

| Notebook | What changes | Comparison to make after training |
|---|---|---|
| [13A · Hierarchical uniform pooling](../notebooks/phase13/13a_convnext_tiny_uniform_final.ipynb) | Average all 49 locations throughout training and prediction. | Compare with the original Phase 12B independent attention model. |
| [13B · Residual anatomical attention](../notebooks/phase13/13b_convnext_tiny_residual_final.ipynb) | Add a bounded attention correction and supervise both scores. | Compare with 13A and 12B. This changes the head and supervision together. |
| [13C · Ordinary ranking](../notebooks/phase13/13c_convnext_tiny_residual_rank_final.ipynb) | Ask the final positive score to exceed the negative score by a fixed margin. | Compare with 13B to measure the effect of adding ranking. |
| [13D · Uniform-reference ranking](../notebooks/phase13/13d_convnext_tiny_residual_uniform_final.ipynb) | Require an improvement over the pair's own uniform-pooling gap. | Compare with 13C to isolate the change of reference. |
| [13E · Uniform and exchanged-reference ranking](../notebooks/phase13/13e_convnext_tiny_residual_swap_final.ipynb) | Use the harder of the uniform and exchanged-map references. | Compare with 13D to test the added value of exchange, then check 13C, 13B, 13A and 12B. |

1. Import each notebook separately into a private Kaggle notebook. Attach **nithoukhan1/multibonex**, using the same V2 input as Phase 12B. Enable internet and a GPU. No earlier checkpoints, BoneFract or manual edits are required.
2. Use **Save Version → Save & Run All** once per notebook. With two GPU slots, start 13A and 13B, then 13C and 13D, then 13E. Each notebook can start whenever a slot is available. Each seed starts from ImageNet weights.
3. Look for **VERIFIED PHASE 13A COMPLETE** or the corresponding letter. Download the entire output ZIP and the executed notebook. Save both under **classification-study/output** with the original notebook stem and extensions .zip and .ipynb. Keep the saved-version link in the private progress log.
4. Keep all seed directories, logs, best.pt, last.pt, predictions, configurations, histories, checksums, seeds.csv, summary.json and the comparison CSV. Repeating in a preserved workspace rechecks completed seeds and can resume the current seed from last.pt. A fresh Kaggle session may have no previous files. Preserve any partial outputs separately before restarting.

[Run register](../notebooks/phase13/runs.csv) · [Original 13A revision](https://github.com/nithoukhan1/MultiBoneX/commit/2cbca714fa4aec1a2d34154c44d8a0c43634060b) · [13B–E revision](https://github.com/nithoukhan1/MultiBoneX/commit/ee9d97115d6e3a62dcb1ae0d58a400586a1b7d63) · [Phase 12 results](../results/phase12/README.md)

## What the model learns

Imagine two wrist images, one labeled positive and one negative. The model first averages local features. Suppose these baseline scores differ by 0.40 logits, positive minus negative. Suppose exchanging their attention maps yields a gap of 0.55 and using their own maps yields 0.60. With a 0.10 margin, ordinary ranking asks for 0.10, the uniform reference asks for 0.50 and the dual reference asks for 0.65. Only 13E assigns a penalty in this example. Its unweighted loss is 0.05. These numbers illustrate the rule.

ConvNeXt-Tiny produces a 7 × 7 feature grid. A projection maps each location to 128 values. The anatomy branch predicts 11 region probabilities. For each candidate region, the uniform feature mean and region embedding produce a baseline status logit b. Let h represent the projected features, w the learned spatial weights for this region and v its bias-free readout. The additional score is

    correction = tanh(v · sum_i [(w_i − 1/49) h_i])
    status logit = b + correction

The correction is bounded by one logit in magnitude. Equal attention weights make it exactly zero. At inference the two status probabilities for each region are multiplied by the predicted region probability to form 22 joint probabilities. Summing the positive probabilities gives one image-level status score. Neither the true anatomy nor a paired image is needed at inference.

All residual models have 28,041,036 parameters. Supervision uses anatomy cross-entropy plus 0.5 times each of the baseline and corrected binary cross-entropies on the training region. For 13C–E add 0.1 times the mean paired hinge loss

    max(0, 0.1 + reference − own_gap)

Each gap is the positive logit minus the negative logit. The reference is zero for 13C, the baseline gap for 13D and the larger of the baseline and exchanged-map gaps for 13E. The exchange moves only spatial weights between images of the same anatomy. Each recipient retains its own features. The uniform reference is computed inside the current model, so 13D and 13E need no 13A files.

We chose all eligible pairs, including easy pairs, and held the hinge, margin, weighting and gradient scope constant across 13C–E. Only the attention scorers receive gradients from the ranking term. The reference, baseline logits, readout and feature inputs are detached for this term. Ordinary supervision still updates all active paths. This matched 13C control differs from the earlier softplus ranking experiment. The values are exploratory choices from the [design proposal](ATTENTION_EXTENSION.md).

## Training and interpretation

Keep the verified 7,306 training and 1,826 validation images, 224 × 224 inputs, float32, batch 32, AdamW at 0.0001 with weight decay 0.0001, cosine scheduling, at most 35 epochs and patience seven. Each epoch uses 3,094 same-region pairs from distinct similarity families and 1,118 unpaired images. Unpaired images still contribute supervised losses. Select by mean within-region status AUROC. The 3,066 official test images stay closed.

The notebooks compare against [verified 12B scores](../results/phase12/runs.csv) after training. Each comparison is **12B minus the current model**, paired by seed. Negative AUROC, joint macro F1 and accuracy differences favor the new fit in percentage points. A positive Brier difference favors the new fit in raw units. The headline comparison for exchange still requires joining 13E with 13D.

After return, verify checksums and checkpoint replay. Match images and seeds before computing paired differences. Report individual seeds, their mean and sample standard deviation. Resample the same similarity families across models and seeds for descriptive paired intervals, then check all 11 regions, joint macro F1, accuracy, Brier score, sensitivity and specificity at 0.5, runtime and memory. Include plain ConvNeXt-Tiny and the earlier attention controls. Inspect the 13E history field **swap_stronger_fraction**. It counts how often exchange raises the reference, which alone says nothing about improved discrimination.

Require evidence against simpler controls before crediting the dual reference. Similar performance supports keeping a simpler alternative. Validation reuse makes these findings exploratory. Image-level performance does not establish lesion localization or clinical validity.

## Engineering evidence

The local GPU checks used 44 training images and 22 separate training-only probes per fit. All 15 combinations passed. The tests cover the zero correction, ranking arithmetic, gradient scope and checkpoint reload. A two-epoch interrupted 13E run matched uninterrupted model weights. All 105 scheduled seed-epoch combinations passed pair and coverage checks. Offline notebook tests used simulated full-size outputs to exercise the commands, comparisons, completed-seed checks and rejection of a corrupted checkpoint.

Rebuild with `python scripts/build_phase13.py` and check with `python scripts/test_phase13_launchers.py`. Local GPU tests are in `scripts/test_phase13a.py` and `scripts/test_residual13.py`. They require the local dataset and pretrained weights. No local smoke score is a study result.
