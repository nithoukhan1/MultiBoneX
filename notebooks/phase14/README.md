# Phase 14 • Full MultiBoneX V2 training

Each notebook fits three independent 22-class classifiers in order, using seeds 17, 41 and 73. The 15 notebooks are independent and may run concurrently. [runs.csv](runs.csv) specifies all 45 fits, file digests and output paths.

| Backbone | Standard classifier | Added SE | Added CBAM | Approximate GPU hours per notebook |
|---|---|---|---|---|
| EfficientNet-B3 | 14a1 | 14b1 | 14c1 | 2.6–2.7 |
| DenseNet-121 | 14a2 | 14b2 | 14c2 | 2.7–2.8 |
| ResNet-50 | 14a3 | 14b3 | 14c3 | 2.7–2.9 |
| ConvNeXt-Tiny | 14a4 | 14b4 | 14c4 | 5.9–6.1 |
| Swin Transformer Tiny | 14a5 | 14b5 | 14c5 | 3.5–3.7 |

These are planning estimates from prior project timings scaled by update count. Actual GPU, input throughput and setup time can change them substantially. All five backbones retain their native blocks. EfficientNet-B3 already includes squeeze-and-excitation (SE). The SE and convolutional block attention module (CBAM) groups add a block on the final feature map before pooling.

## Launch on Kaggle

1. Import one .ipynb per new Kaggle notebook. Use the filename without the extension as its title. Start with 14a4, 14b4 and 14c4 if three slots are available. All other groups can run in any order.
2. Attach **nithoukhan1/multibonex** with the complete V2 release, including metadata and reports. No other dataset or prior output is needed. The notebook locates nested folders automatically. If there are multiple copies, set ROOT_OVERRIDE to the directory containing train_val and test, typically /kaggle/input/datasets/nithoukhan1/multibonex/MultiBoneX_V2/MultiBoneX_V2/dataset.
3. Enable one GPU and Internet. Use **Save Version → Save & Run All**. The launcher gets the [pinned trainer](https://github.com/nithoukhan1/MultiBoneX/tree/1d5e41386feda70977072fbbe303d2d7ed78aa9c/scripts) from GitHub and verifies six source digests. It downloads and checks the appropriate ImageNet weights. Kaggle supplies the Python packages.
4. Check the last line starting with **VERIFIED PHASE 14 COMPLETE** and the three seeds. Download the entire output ZIP and executed notebook. Name both with the original stem, for example 14a4_convnext_tiny_flat22_all21717.zip and 14a4_convnext_tiny_flat22_all21717.ipynb. Save both in classification-study/output. Keep weights, predictions and logs private.

## Training contract

- The official manifest defines the 21,717 files. The trainer checks its identity and every image digest. It includes all 18,651 train_val images and 3,066 former test images, including all 8,644 offline augmentations in the release. It keeps images previously excluded for similarity. There are zero validation and zero held-out images. Extra files outside the manifest are ignored.
- Every epoch shuffles without replacement. Each image contributes once per epoch including the last 21-image batch. Each fit uses 12 × 679 = 8,148 AdamW updates. This is close to the old upper budget of 35 × 229 = 8,015 updates. This is a fixed budget choice, with no early stopping or validation tuning.
- 224 × 224 grayscale replicated to three channels, ImageNet normalization, random rotation up to five degrees and contrast 0.9–1.1. Train the entire model in float32 with batch size 32, cross-entropy, initial learning rate 0.0001, weight decay 0.0001 and cosine decay. Class order is stored in config.json.
- Each seed starts with fresh model and optimizer state. Training history records per-epoch sample count, order fingerprint, updates, loss, accuracy, GPU and timing. The final model is reloaded to score all training images without random transformations. Positive probability sums the 11 positive class probabilities.

## Outputs and interrupted sessions

The job directory contains coverage.json, seeds.csv and summary.json. Each of seed17, seed41 and seed73 contains config.json, history.json, training_metrics.json, training_predictions.csv, checksums.json and these checkpoints.

| Checkpoint | Purpose |
|---|---|
| final.pt | Primary weights after the full fixed schedule |
| best.pt | Lowest online training loss, for reference only |
| last.pt | Most recent saved epoch with optimizer and scheduler for recovery |

Rerun the training cell to resume if the working folder still exists. For a new session, mount your own previously preserved, extracted output as a private Kaggle input. Set RESTORE to the matching job directory containing the seed folders. Run with the same Python, PyTorch and torchvision versions in a clean session. Completed seeds are checked and skipped. Interrupted seeds continue after the last saved epoch. A partial epoch is replayed. If no output was preserved a fresh run is required. Keep the log beside the job folder.

**Interpretation.** Accuracy, macro-F1, AUROC and Brier score are in-sample diagnostics. They cannot establish performance on unseen images, an architecture advantage on new patients, or superiority over a published test result. Do not use these weights to initialize a later evaluation on the original V2 test set. Preserve previous split-based experiments separately. A performance claim for these exact checkpoints requires independent data with compatible labels and an overlap audit.

## Source and checks

The complete package includes the training scripts, generator and local tests. With Python, PyTorch, torchvision, NumPy, pandas, Pillow, scikit-learn and nbformat installed, run from the extracted project directory.

```bash
python scripts/build_all14.py
python scripts/test_all14_launchers.py
python scripts/test_all14.py
```

The launcher tests expect ../MultiBoneX_V2/dataset with its original metadata and simulate remote services. GPU smoke tests also require the five pinned ImageNet files in artifacts/ and use a small training fixture. These tests are optional for Kaggle. Rebuilding creates a private artifacts/phase14/progress.csv only when one does not already exist.

For direct GPU execution from the source bundle, replace the example data path with the V2 dataset folder.

```bash
python -u scripts/train_all14.py --job 14a4 --root /path/to/MultiBoneX_V2/dataset --work ./output --revision 1d5e41386feda70977072fbbe303d2d7ed78aa9c
```
