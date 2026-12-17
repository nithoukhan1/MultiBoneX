# What does anatomy-specific attention add to a radiograph classifier?

17 December 2026 · Exploratory analysis after [Phase 12](../phase12/README.md). No new fits or test inference. The [confirmation draft](../../docs/PHASE_13_REVIEW.md) is unchanged.

## Frozen-checkpoint experiment

For each of the 12 independent-attention checkpoints (two backbones, two grids and three seeds), recompute the original prediction before intervention. Check the weight and prediction file hashes and match the original 22 probabilities to within 0.00001 absolute tolerance plus relative tolerance 0.00001. Hold image features, predicted anatomy distribution, region embeddings and status classifier fixed. Change only the spatial weights used to summarize the features.

| ConvNeXt-Tiny, final 7 × 7 grid | Regional AUROC | Joint macro F1 | Joint accuracy | Brier ↓ |
|---|---:|---:|---:|---:|
| Original 12B | 87.54% | 78.24% | 78.50% | 0.1823 |
| Equal weights over 49 locations | 87.35% | 72.29% | 72.42% | 0.2156 |
| Average of eleven maps | 86.92% | 76.90% | 76.16% | 0.1973 |
| Different anatomy map on the same image | 86.69% | 75.44% | 74.79% | 0.2108 |
| Same candidate map from another image in the same region | 86.55% | 74.59% | 74.96% | 0.2086 |

The different-head experiment averages metrics over ten cyclic permutations, covering every alternative once per candidate. The donor experiment averages ten permutations within the true anatomical region, excluding the recipient's own image-similarity family. It uses true anatomy solely to form diagnostic comparison groups. Each recipient retains its own 49 feature vectors. Maps may be misaligned across views, positions and crops. No diagnostic labels were used to choose donors. Values average metrics over seeds 17, 41 and 73 on the same 1,826 validation images.

| Model | Original regional AUROC | Equal weighting | Original advantage, points |
|---|---:|---:|---:|
| ConvNeXt-Tiny 14 × 14 | 86.67% | 84.26% | +2.42 |
| ConvNeXt-Tiny 7 × 7 | 87.54% | 87.35% | +0.19 |
| EfficientNet-B3 14 × 14 | 87.54% | 82.31% | +5.23 |
| EfficientNet-B3 7 × 7 | 86.88% | 86.97% | −0.09 |

The final-grid models were less sensitive to uniform weighting on regional AUROC. This is evidence of reliance at inference, not an estimate of the benefit of training with attention. Original and altered predictions share a trained encoder and classifier. Equal weighting may produce features unlike those encountered during training. A small change in average AUROC can hide large probability shifts. For example, 12B's mean absolute status probability change under equal weighting was 15.40 percentage points. A trained uniform-pooling control is the next informative baseline.

## Additional controls on ConvNeXt-Tiny

We transferred each corresponding seed's independently trained 14 × 14 maps by summing attention mass over 2 × 2 blocks. Used alone on the final features they gave 86.90% regional AUROC and 75.20% macro F1. A 50/50 blend with 12B gave 87.41% and 77.62%. This transfer does not test end-to-end multiscale learning.

As a separate sensitivity check, estimate a candidate-specific additive correction to match each altered branch's mean conditional logit to that of the original model, weighted by predicted anatomy probability. Use the other four of five image-family folds to estimate each correction. This diagnostic uses the original model as a reference and no status labels. Corrected uniform pooling gave 86.93% AUROC and 69.74% macro F1. An additive shift alone did not restore the observed performance. It is not an independent validation cohort or an optimized calibration procedure.

[Aggregate estimates](means.csv) · [All interventions](substitutions.csv) · [Transfer and logit controls](convnext_controls.csv) · [Optional method proposal](../../docs/ATTENTION_EXTENSION.md)

~~~text
python scripts/probe_phase12_attention.py
python scripts/probe_phase12_transfer.py
~~~

Both commands require local checkpoint files, the private Phase 13 draft register, the verified V2 tree, original pretrained weights and CUDA. No training or test scoring is performed.
