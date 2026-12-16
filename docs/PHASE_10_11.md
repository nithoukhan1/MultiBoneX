# Phases 10 and 11 · Kaggle run guide

**Prepared 16 December 2026. No Phase 10 or 11 Kaggle run has been started.** First check the four [Phase 09 exports](PHASE_09.md). These launchers do not consume any previous checkpoints. Wait for the Phase 09 review to catch any shared protocol issue before spending GPU time.

## Launch order

Each link below is a separate private Kaggle import. With two available GPU slots, use one row at a time. With one slot, run the two imports in succession. If more slots are available, jobs can run independently.

| Phase 10 wave | First job | Second job |
|---|---|---|
| 1 · seed 41 | [10a plain 22-class](../notebooks/phase10/10a_flat22_seed41.ipynb) | [10d hierarchical uniform pooling](../notebooks/phase10/10d_uniform_seed41.ipynb) |
| 2 · seed 41 | [10b extra Squeeze-and-Excitation](../notebooks/phase10/10b_se22_seed41.ipynb) | [10c binary](../notebooks/phase10/10c_binary_seed41.ipynb) |
| 3 · seed 73 | [10e plain 22-class](../notebooks/phase10/10e_flat22_seed73.ipynb) | [10h hierarchical uniform pooling](../notebooks/phase10/10h_uniform_seed73.ipynb) |
| 4 · seed 73 | [10f extra Squeeze-and-Excitation](../notebooks/phase10/10f_se22_seed73.ipynb) | [10g binary](../notebooks/phase10/10g_binary_seed73.ipynb) |

Use the [Phase 10 run list](../notebooks/phase10/runs.csv) to map files to the exact [Phase 09 trainer](https://github.com/nithoukhan1/MultiBoneX/commit/75e944e797438764d4da051e4c4b547cd63835f3). Only the training seed changes for each method. Binary classification provides no 22-class or anatomical accuracy.

## Phase 11

Start with the paired seed-17 jobs on each backbone. Review the first exports before repeating. Then complete all five methods across all three seeds regardless of initial rank. Each backbone has 15 independent notebooks. See the [complete run list](../notebooks/phase11/runs.csv).

| Backbone | Wide shared | Independent regional | All 15 launchers |
|---|---|---|---|
| DenseNet-121 | [11a01](../notebooks/phase11/densenet121/11a01_densenet121_wide_seed17.ipynb) | [11a02](../notebooks/phase11/densenet121/11a02_densenet121_independent_seed17.ipynb) | [DenseNet-121](../notebooks/phase11/densenet121) |
| ResNet-50 | [11b01](../notebooks/phase11/resnet50/11b01_resnet50_wide_seed17.ipynb) | [11b02](../notebooks/phase11/resnet50/11b02_resnet50_independent_seed17.ipynb) | [ResNet-50](../notebooks/phase11/resnet50) |
| ConvNeXt-Tiny | [11c01](../notebooks/phase11/convnext_tiny/11c01_convnext_tiny_wide_seed17.ipynb) | [11c02](../notebooks/phase11/convnext_tiny/11c02_convnext_tiny_independent_seed17.ipynb) | [ConvNeXt-Tiny](../notebooks/phase11/convnext_tiny) |
| Swin Transformer Tiny | [11d01](../notebooks/phase11/swin_t/11d01_swin_t_wide_seed17.ipynb) | [11d02](../notebooks/phase11/swin_t/11d02_swin_t_independent_seed17.ipynb) | [Swin Transformer Tiny](../notebooks/phase11/swin_t) |

| Training seed | Wide shared | Independent | Plain 22-class | Added SE | CBAM |
|---|---|---|---|---|---|
| 17 | 01 | 02 | 03 | 04 | 05 |
| 41 | 06 | 07 | 08 | 09 | 10 |
| 73 | 11 | 12 | 13 | 14 | 15 |

## Save each run

1. Import one launcher into a fresh private Kaggle notebook. Use its filename without the extension as the notebook name.
2. Attach the same nithoukhan1/multibonex release as Phase 09. Choose one GPU, preferably the same T4, and enable internet. Leave all cells unchanged. Automatic discovery locates the dataset. Each launcher checks the code revision, source hashes and pretrained weights. No BoneFract or previous outputs are needed.
3. Use **Save Version → Run All** once. Check for **VERIFIED PILOT RUN** at the end. Preserve failures and their logs separately.
4. Save the complete ZIP and the executed notebook from the same version under classification-study/output with the exact stem from runs.csv. Keep both private. Record the saved version URL and run status in the local progress sheet. Returning one pair of jobs at a time is fine.
5. Run the local audit only after those files have arrived. An example for the first two runs of each phase follows.

~~~text
python scripts/audit_pilot.py --runs 10a 10d
python scripts/audit_pilot.py --runs 11a01 11a02
~~~

The audit checks executed source, split, schedules, class and image order, archive checksums, model and weight identity, metrics and checkpoint replay. Use the local GPU and the verified pretrained files in artifacts. Keep saved version URLs and individual predictions out of public commits.

**Storage.** Retaining best.pt, last.pt and AdamW state requires roughly 1.4 GB for Phase 10 and 20.8 GB for Phase 11, estimated from parameter counts at 16 bytes per parameter. ZIPs and logs need additional space. Plan around 50 GB free for both phases together, or use a private second drive for archived batches. Confirm a verified copy before moving anything.

## Fixed development comparison

All jobs use the same 7,306 training and 1,826 validation images, 224 × 224 input, batch size 32, float32, AdamW, initial learning rate and weight decay 0.0001, cosine schedule, 35-epoch maximum and patience seven. Select the earliest highest mean of the eleven within-region AUROCs. All 3,066 official test images remain outside scoring. Full-release refitting and external evaluation are separate.

[Phase 11 trainer](https://github.com/nithoukhan1/MultiBoneX/commit/1a059eca03dd8518ec8c49e37375c9d513cfbd95) uses the torchvision ImageNet-1K V1 file for each backbone with full SHA-256 verification. DenseNet uses denseblock3, ResNet uses layer3, ConvNeXt and Swin use the third stage. Each supplies a 14 × 14 grid projected to 128 features per location. The final 7 × 7 grid follows the native normalization and pooling order. Added SE and CBAM operate on final spatial features before averaging. Swin layout is converted from channels-last. The two regional variants share parameter count, initialization and classifier within each backbone. Compare independent minus wide within the same backbone and seed before comparing absolute results across architectures.

## Verification before launch

All eight seed-specific Phase 10 jobs passed a one-epoch GPU check with reduced training-only samples and the pinned trainer. For Phase 11 each backbone reproduced its native pretrained logits before replacing the classifier. All twenty backbone and method combinations passed one-epoch training, checkpoint reload and prediction replay at seed 17 on 44 training examples and 22 training-only probes. Independent attention and CBAM also passed a synthetic batch of 32 with backward propagation and an optimizer step on all four backbones. These are engineering checks. No full training metrics exist yet.

~~~text
python scripts/build_phases_10_11.py
python scripts/test_phase_launchers.py
python scripts/test_cross_backbone.py
~~~

The builder regenerates the 68 notebooks and run lists from the Phase 09 template. The first test checks every generated configuration, output path and seed schedule. The second requires local weights, CUDA and the project data. It uses only training fixtures.
