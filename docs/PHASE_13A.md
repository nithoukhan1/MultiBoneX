# Phase 13A · ConvNeXt-Tiny with uniform spatial pooling

[Import notebook](../notebooks/phase13/13a_convnext_tiny_uniform_final.ipynb) · [Phase 13 register](../notebooks/phase13/runs.csv) · [Phase 12 results](../results/phase12/README.md)

17 December 2026. This exploratory control is the first experiment in the [attention extension](ATTENTION_EXTENSION.md). It has no effect on the [draft confirmation register](PHASE_13_REVIEW.md). No test access.

## Question and comparison

Does learning eleven separate spatial distributions improve status discrimination over training the hierarchical classifier with equal weights from the first batch? Phase 12B gave 87.54% validation regional AUROC, 78.24% joint macro F1 and 78.50% accuracy. The [post-training replacement](../results/phase12_attention/README.md) gave a different experiment because its model learned with attention before the intervention.

Both models start with the same pretrained ConvNeXt-Tiny, global anatomy branch, 768-to-128 projection of the 7 × 7 final grid, 32-dimensional region embeddings and shared conditional status classifier. Phase 13A averages all 49 projected vectors before attaching each region embedding. This removes 91,520 scorer parameters and leaves 27,948,108 trainable parameters. The separate Phase 12A wide shared control remains the parameter-matched comparator. No residual correction, counterfactual objective or ranking penalty is active.

Keep the fixed V2 development split of 7,306 training and 1,826 validation images, image size 224, batch 32, float32, AdamW, learning rate and weight decay 0.0001, cosine schedule, 35 epochs maximum and early stopping after seven epochs without improvement. Select on equally weighted mean status AUROC within the eleven true regions.

## Run on Kaggle

1. Import the [13A notebook](../notebooks/phase13/13a_convnext_tiny_uniform_final.ipynb) privately. Attach **nithoukhan1/multibonex** at the same version as 12B. Enable internet and select a GPU, preferably T4. No previous checkpoint or BoneFract input is needed.
2. Use **Save Version → Save & Run All** once. Seeds 17, 41 and 73 run in order in fresh processes. Leave the configuration unchanged. The launcher discovers the dataset, checks [the pinned trainer](https://github.com/nithoukhan1/MultiBoneX/commit/2cbca714fa4aec1a2d34154c44d8a0c43634060b) and verifies the artifacts of each fit.
3. Wait for **VERIFIED PHASE 13A COMPLETE**. Save the executed notebook and entire output ZIP in classification-study/output using the stem **13a_convnext_tiny_uniform_final**. Record the saved version link privately. Each seed folder contains best.pt, last.pt, config.json, metrics.json, history.json, validation_predictions.csv and checksums.json. Preserve the adjacent seed logs and the group files seeds.csv, summary.json and 12b_minus_13a.csv.
4. A repeat in the same preserved working directory verifies completed seeds and attempts to resume an interrupted seed with compatible checkpoints. A new session may start from scratch. Preserve failed outputs separately and check the error before retrying.

## After the return

Compare **12B minus 13A** within seed. Positive differences in regional AUROC, joint macro F1 and joint accuracy favor learned attention. They are in percentage points. Positive Brier differences favor uniform pooling and stay in original units. The embedded reference values come from the verified Phase 12 table and are used only after fitting and selection.

Recheck archive integrity, schedules, predictions and checkpoint replay locally. Compute paired intervals across the same image-similarity families before interpreting differences. Show all three seeds and compare cost and calibration. If 13A performs similarly or better, keep it as a serious baseline. A small difference cannot prove equivalence. The [remaining Phase 13 experiments](PHASE_13.md) can run independently.

## Engineering checks

All three seeds passed a short local GPU check with 44 training images and 22 separate training-only probes at batch four. Tests verified identical shared initialization, equal spatial gradients, normalized joint probabilities, actual updates to the shared layers, checkpoint reloads and seed isolation. The offline notebook check used simulated full-size records to verify commands, recovery of completed fits, rejection of a corrupt checkpoint and the signed paired comparison. These checks provide no full-training results.

~~~text
python scripts/build_phase13a.py
python scripts/test_phase13a_launcher.py
python scripts/test_phase13a.py
~~~
