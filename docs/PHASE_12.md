# Phase 12 · Four Kaggle notebooks, three seeds per notebook

**Completed 17 December 2026.** [All 12 fits verified](../results/phase12/README.md). The original launch instructions follow. The [feature-stage question and decision rules](PHASE_12_DECISION.md) are unchanged. The launch unit is now one method and one backbone. Each notebook verifies seed 17 before automatically training 41 and then 73. There is no manual pause between seeds.

| Wave | Notebook | Backbone | Pooling method | Seeds |
|---|---|---|---|---|
| 1 | [12A](../notebooks/phase12/12a_convnext_tiny_wide_final.ipynb) | ConvNeXt-Tiny | Wide shared | 17, 41, 73 |
| 1 | [12B](../notebooks/phase12/12b_convnext_tiny_independent_final.ipynb) | ConvNeXt-Tiny | Independent regional | 17, 41, 73 |
| 2 | [12C](../notebooks/phase12/12c_efficientnet_b3_wide_final.ipynb) | EfficientNet-B3 | Wide shared | 17, 41, 73 |
| 2 | [12D](../notebooks/phase12/12d_efficientnet_b3_independent_final.ipynb) | EfficientNet-B3 | Independent regional | 17, 41, 73 |

## Run on Kaggle

1. Import each .ipynb into its own private Kaggle notebook. Attach the same nithoukhan1/multibonex input version as Phase 11. The setup locates V2 automatically. No earlier models or BoneFract files are needed.
2. Enable internet and a GPU. Use a T4 if available to match prior training. Use **Save Version → Save & Run All**. With two GPU slots start 12A and 12B together, then 12C and 12D. With one slot run them sequentially. Each notebook uses one GPU.
3. Confirm the final log contains **VERIFIED PHASE 12 GROUP** with the expected group and all three seeds. The notebook shows each fit plus the arithmetic mean and sample standard deviation across seeds. Save the executed notebook and the complete output ZIP under classification-study/output using the exact input stem. For example, save 12a_convnext_tiny_wide_final.ipynb and 12a_convnext_tiny_wide_final.zip. Record the Kaggle saved-version link in the private progress file.
4. Return all four notebook and ZIP pairs. Retain the full output directory tree, including logs. The [run register](../notebooks/phase12/runs.csv) assigns each of the twelve fits its folder, parameter count, notebook digest and pinned code revision.

## Outputs and recovery

Each group writes seeds.csv after each successful seed and summary.json after all three. Each seed17, seed41 and seed73 subfolder holds best.pt, last.pt, config.json, history.json, metrics.json, validation_predictions.csv and checksums.json. Each seed log is beside the three folders. Keep all checkpoints and individual predictions private.

Each fit starts in a new process with ImageNet initialization. The only resume path is the last checkpoint in the same seed directory. Re-executing the training cell in the same preserved workspace checks completed seeds and resumes an interrupted one if its checkpoint pair is intact and compatible. A new Kaggle session may have no saved working files. A clean session starts all three fits again. Preserve incomplete files before troubleshooting. Never move checkpoints between seeds.

## Experiment controls

Both status classifiers receive 49 final feature vectors projected to 128 channels. Anatomical pooling retains the native backbone implementation. Wide shared attention uses one distribution across candidate regions. Independent attention retains eleven. The two variants match initial parameters and parameter counts by backbone and seed. ConvNeXt-Tiny uses 28,039,628 parameters and EfficientNet-B3 uses 11,022,484.

Keep 224 × 224 inputs, 7,306 training images, 1,826 validation images, batch size 32, float32, AdamW, initial learning rate and weight decay 0.0001, cosine schedule, zero ranking weight, 35 epochs maximum and patience 7. Each seed selects its own checkpoint by validation mean within-region status AUROC. The official test remains closed.

## Local checks

All 12 combinations passed one-epoch GPU checks at batch size four with 44 training examples and 22 additional training-only probes. Checks covered both feature stages, initialization, gradients, normalized attention, predictions, checksums and reloads. All four notebooks were tested offline with local pinned files and simulated full-size output records for the orchestration, summary and corruption checks. No full Phase 12 training or Kaggle execution was performed during preparation.

~~~text
python scripts/build_phase12.py
python scripts/test_phase12_launchers.py
python scripts/test_phase12.py
~~~

The [training revision](https://github.com/nithoukhan1/MultiBoneX/commit/af837427c4ffd1988f6a55d85065c535c574ce41) is pinned in all four notebooks. The last test needs local training data, weights and CUDA.
