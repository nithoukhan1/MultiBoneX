# Phase 09 · Four EfficientNet-B3 baselines at seed 17

**Completed 17 December 2026.** All exports passed review. See the [individual results and paired comparisons](../results/cross_backbone/README.md). The launch instructions below are retained for reproducibility.

| Launcher | Question |
|---|---|
| [09a plain 22-class](../notebooks/09a_flat22_seed17.ipynb) | How well does the standard EfficientNet-B3 head perform under the matched schedule? |
| [09d hierarchical uniform pooling](../notebooks/09d_uniform_seed17.ipynb) | How much does learning which local features to pool add beyond the same hierarchical heads and regional embeddings? |
| [09b extra Squeeze-and-Excitation](../notebooks/09b_se22_seed17.ipynb) | Does one more channel gate help the plain classifier? The added gate follows the final convolutional block with reduction ratio 16. |
| [09c direct binary](../notebooks/09c_binary_seed17.ipynb) | Can the simpler two-output classifier rank positive and negative cases as well? Joint and anatomical accuracy do not apply. |

## Run each once

1. Import the local launcher into its own fresh private Kaggle notebook. Use the file stem as the notebook name.
2. Attach nithoukhan1/multibonex with the V2 release used in phase 08. Enable internet and select a single GPU, preferably the same T4 as before. No BoneFract, weights or previous outputs are required.
3. Leave the source revision, seed, MANIFEST, RESUME and ROOT_OVERRIDE unchanged. Use Save Version and Run All. A separate interactive training run would duplicate the work.
4. Confirm the final log shows **VERIFIED PILOT RUN**. Save the complete output ZIP and executed notebook in the local classification-study/output folder using the launcher stem for both files. Retain the saved version URL. Keep all returned artifacts private. If a run fails, keep its version and log separately.
5. Once all four pairs are present, run `python scripts/audit_pilot.py --group-a` locally to archive, recompute and replay the validation predictions. The four checks are setup for the next matched repeats with seeds 41 and 73.

## Scope

All runs pin [the matched trainer](https://github.com/nithoukhan1/MultiBoneX/commit/75e944e797438764d4da051e4c4b547cd63835f3). The split has 7,306 training and 1,826 validation images. The 3,066 official test images are excluded from model evaluation. Full-development refitting is a [later experiment](../results/split_policy/README.md). Retain the optimizer, float32 precision, batch size 32, 35-epoch maximum, patience seven and mean within-region AUROC checkpoint criterion used for the previous comparisons. Uniform pooling removes the attention scorers and thus has fewer parameters. Keep the earlier capacity-matched controls in the analysis.

Local checks used one epoch per model with 44 training images and 22 additional training-only probes, batch size eight. Each best checkpoint reloaded and reproduced its saved predictions. The four launchers use the original full split and batch size for Kaggle. No performance estimate comes from the local checks.
