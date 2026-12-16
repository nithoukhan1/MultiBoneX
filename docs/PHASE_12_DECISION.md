# Phase 12 proposal · Which feature stage should the status classifier use?

17 December 2026 · Exploratory development proposal following [Phases 09–11](../results/cross_backbone/README.md). No jobs launched. [Four three-seed notebooks and run instructions](PHASE_12.md) are ready. The earlier [confirmation plan](CONFIRMATION_PLAN.md) remains a draft. Resolve the candidate list and contrasts before any official test inference.

## Why this experiment

Anatomy accuracy averaged 98.67% with independent attention. Status errors within the right anatomy account for most wrong joint predictions. Giving each region its own spatial summary improved mean regional AUROC against a matched shared summary by 0.84 percentage points. Against a plain 22-class classifier the same model lost 0.92 points across five backbones.

The plain classifier reads the final representation. In our hierarchical classifier, final features predict anatomy. The conditional positive/negative classifier reads earlier spatial features and region embeddings. Final features influence marginal status via the anatomy probabilities, but the status classifier cannot directly examine them. That is a plausible explanation for the gap. Output factorization, projection width and optimization could also matter.

## Question and design

Will giving the status classifier access to the final feature grid improve classification, and does independent pooling still help when both pooling methods see that grid?

| Backbone | Existing comparisons at 14 × 14 | Proposed at 7 × 7 | New fits |
|---|---|---|---:|
| ConvNeXt-Tiny | Wide shared, independent, plus plain final-stage reference | Wide shared and independent, each with seeds 17, 41 and 73 | 6 |
| EfficientNet-B3 | Wide shared, independent, plus plain final-stage reference | Wide shared and independent, each with seeds 17, 41 and 73 | 6 |

ConvNeXt-Tiny has strong plain macro F1. Independent pooling gained 0.98 AUROC points over wide sharing while trailing plain by 1.34. EfficientNet-B3 is the only backbone where the independent mean exceeded plain. Both choices were informed by validation outcomes. They probe contrasting cases and cannot establish generalization to arbitrary backbones.

1. Keep preprocessing, frozen data split, pretrained weights, batch plans, optimization, loss, anatomy branch, embeddings, seed set, checkpoint rule, 35-epoch cap and seven-epoch patience unchanged. Reuse earlier runs only after verifying the 14 × 14 code path reproduces its outputs and settings.
2. Route the final spatial grid into the existing 128-dimensional status projection. Change its input channels to match the final stage. Keep the original anatomy pooling and its normalization. Keep the wide shared and independent variants parameter matched within a stage. Check initialization, gradients, normalized attention, joint probabilities, reload and run IDs with training-only examples. The final grid has 49 locations instead of 196. Stage, grid resolution and projection size change together, so we can estimate only their combined effect.
3. Launch the two ConvNeXt-Tiny notebooks first. Each checks the outputs of seed 17 before automatically continuing with seeds 41 and 73. Each fit records peak memory. Complete both backbones regardless of the first ranking. Technical failures require a documented repair and repeat. Archive the notebooks, original ZIPs, best checkpoints, configuration hashes, curves and prediction files as before.

## Analysis decided before starting

Use the same within-region status AUROC averaged over eleven regions, then seeds. Report percentage-point changes for each backbone separately. Use the arithmetic mean across the two selected backbones as a descriptive summary. Keep each seed visible.

- Primary practical comparison: final-grid independent attention minus plain classification. Report the change from intermediate to final grid for independent attention alongside it.
- Mechanism comparison: subtract wide shared from independent at each stage, then subtract the 14 × 14 difference from the 7 × 7 difference. A positive difference means the independent pooling advantage increased at the final stage. An improvement for both variants with little change in their gap points to a shared benefit from the feature stage.
- Include the existing added SE and CBAM references, 22-class macro F1 and accuracy, Brier score, status-only errors, per-region estimates, parameters and runtime. Use the same paired image-family bootstrap draws for both stages and all seeds. Include descriptive 95% intervals. Patient identifiers are unavailable. These are exploratory comparisons on the same development sample.

## Decision after the twelve runs

- If final-grid independent attention improves on both plain and matched shared pooling on both backbones, review effect sizes, seed consistency, intervals and cost. Consider the method for a locked evaluation. A tiny or uncertain lead still warrants cautious wording.
- If both variants improve similarly, give the feature stage credit. If independent pooling helps only against shared attention, report the scope of that benefit and keep strong conventional classifiers in the main table.
- If gains remain inconsistent, stop expanding the search. Emphasize the controlled study of when regional pooling helps and fails. Preserve the earlier early/late comparison. Removing the region embedding is a separate optional three-seed ablation, outside this budget.

Keep the 3,066-image official test closed until the exact models, eligibility, thresholds, paired comparisons, uncertainty procedure and reporting rules are locked. Keep the conservative split as primary. If full-release refits are included, fix training lengths and all other choices first, use all 18,651 development images only in that separately labeled sensitivity analysis, and disclose the known similarity links. Include all prespecified evaluations in a single test release. BoneFract transfer requires a separate overlap and label review. Neither dataset supports a clinical or localization claim from these experiments alone.
