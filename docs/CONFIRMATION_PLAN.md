# Proposed confirmation plan after phase 08

**16 December 2026 · Draft for review. No protocol lock or test scoring has occurred.**

Working title — *Does Body-Region-Specific Attention Improve Musculoskeletal Radiograph Classification? A Controlled Study on MultiBoneX V2*

## Decision and scientific scope

Stop adding architectures. The [development results](../results/wide/README.md) justify testing a specific hypothesis about spatial pooling. They do not justify claiming overall superiority to EfficientNet-B3 with CBAM. Preserve the original early-versus-late result and all 21 development runs in the study history. The switch to independent regional attention was informed by validation outcomes. Describe this change explicitly in the manuscript.

A useful contribution would quantify whether keeping a separate visual summary for each candidate anatomy helps the network distinguish positive from negative examples within the same body region at fixed parameter count. Both shared controls retain anatomy information later in the classifier. Together they address two alternative explanations, extra parameter capacity and an unusually weak way to combine attention maps. Differences in gradient flow remain part of the intervention.

## Prior work and boundaries

A focused search on 16 December 2026 covered MultiBoneX, MultiBoneX V2, MultiBoneX_V2, Figshare identifier 29936561 and related orthopedic attention and class-specific pooling work. [Ahmad et al.](https://www.mdpi.com/2075-4418/16/17/2841) was the direct application verified in this search. Its V1 figures of 75.03% accuracy and 73.45% macro F1 are historical context. Our V2 validation results use different images and eligibility rules. No additional direct V2 paper was verified in this search. Indexing may be incomplete. Refresh the search before submission.

[CLAM](https://pmc.ncbi.nlm.nih.gov/articles/PMC8711640/) used class-specific attention branches in pathology. [HAMIL-Net](https://pubmed.ncbi.nlm.nih.gov/37948284/) used hierarchical attention for orthopedic studies. [MURA Fusion](https://github.com/srhn45/mura-fusion) describes body-region-specific spatial pooling in public code. [Body-part-aware Xception–Swin](https://www.mdpi.com/2313-433X/12/7/298) routes images to regional abnormality classifiers. Avoid priority claims for anatomical routing, separate attention maps or their combination. The public implementation is evidence of design overlap only.

## Review before the first test inference

1. Confirm the exact V2 release, manifest, image-family graph, label mapping, and split SHA-256 `7bea5dfc28d475c1d085c530a9a117f4e6e7edfb0bb927c90fd544cf5e267fc8`. Audit the removal of 8,644 offline augmentations and 875 linked development images using existing metadata. Confirm zero family crossings, examine which sources and regions lose examples and document unknown patient identity. Expected counts are 7,306 train, 1,826 validation and 3,066 official test. A material leakage or eligibility issue requires revisiting the design before scoring.
2. Reconcile source-specific meanings of positive and negative. Retain the released endpoint and report limits on interpreting it as fracture. BoneFract remains separate pending overlap and label review. Do not infer localization, clinical utility or external generalization from this evaluation.
3. Review the candidate register at `artifacts/phase08_review/candidate_checkpoints.csv` locally. Proposed models are independent regional attention (04e, 05c, 06c), averaged attention maps (06a, 06b, 06d), wide shared attention (08a, 08b, 08c) and EfficientNet-B3 with CBAM (07a, 07b, 07c). Each uses seeds 17, 41 and 73. Keep all twelve best checkpoints and their validation thresholds. Exclude earlier mixed-precision baselines and ensembles. Verify each file digest and record the environment, class order and exact transformations.
4. Implement the evaluator and test it on development or synthetic fixtures first. Reproduce the validation metrics, check paired image order, missing-class handling and repeatability. Freeze the evaluator revision, analysis choices, data digests and private register digest together in a dated record. Obtain project review of this decision before opening the holdout.

## Proposed one-time analysis

- Use each checkpoint once in evaluation mode without augmentation, recalibration or threshold fitting. Retain all 22 probabilities and immutable predictions privately. Check completeness and hashes before comparing with labels. Document any technical rerun and retain the first outputs.
- For each image sum the eleven positive joint probabilities. For each checkpoint compute AUROC separately within each of the eleven supplied regions. Average regions equally, then average equally across the three training seeds. The primary contrasts subtract each shared control from independent regional attention. Compute unrounded differences before converting to percentage points.
- Resample whole test image families with replacement. Use identical draws across all twelve checkpoints, with a fixed random seed of 20261216 and 10,000 valid draws. Recompute all region and seed averages per draw. Record the total draws attempted and reject draws missing either status in any region. If the original test set lacks either status in any region, the primary analysis is unavailable. Do not silently redefine it.
- Report two-sided percentile 95% intervals. **Support the joint claim only if the lower limits for both paired improvements exceed zero.** This is a conjunction requiring both comparisons to succeed. It permits no selection of whichever comparison works better. If either fails, report mixed or inconclusive evidence and all estimates. An interval crossing zero cannot establish equivalence. Discuss effect size and uncertainty even when the criterion is met.
- Report the CBAM difference separately with a paired interval as a practical benchmark. Report individual seeds, 22-class macro F1, joint accuracy, anatomy accuracy, pooled AUROC, average precision, Brier score, sensitivity and specificity at fixed validation thresholds. Show per-region counts and intervals, confusion matrices, status-only errors and a calibration plot. These analyses are secondary. Label any further subgroup, border or attention-map analyses exploratory.
- Report model sizes, observed training costs and measured inference costs on identical hardware. Report image-family and source limitations. These intervals describe sampling of families conditional on the selected checkpoints. Three seeds are not three independent test cohorts.

## Publication decision

If both controls are surpassed, present a controlled result about preserving region-specific summaries. If CBAM remains competitive, show its accuracy, calibration and compute trade-offs prominently. If the shared-control advantage fails to replicate, report that failure and revise the paper around the limits of the approach. Keep the same holdout closed to further model selection in either case. Journal quartile and publication prospects require separate assessment after the results are known.
