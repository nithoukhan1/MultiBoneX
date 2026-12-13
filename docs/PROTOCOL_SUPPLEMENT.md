# Anatomy-conditioned pooling for radiograph classification
## Protocol supplement, 13 December 2026

Read alongside the [study plan](STUDY_PLAN.md), [literature matrix](LITERATURE.md), [operations](RUNBOOK.md) and [tracker](TRACKER.md). This supplement updates the main comparison budget and local checkpoint requirements. All experiments below are planned.

### Title and contribution

Working title: *Does Anatomy-Conditioned Patch Pooling Improve Multi-Region Radiograph Classification? A Controlled Study on MultiBoneX V2*. A question title is appropriate before results. “Anatomy-conditioned” names the variable under test. “Patch pooling” names the operation. “Multi-region radiograph classification” covers anatomy, status and joint labels. The word fracture alone would overstate the specificity of some source labels.

### Closer architectural precedents

The primary search on 13 December covered combinations of MURA, musculoskeletal radiograph, within-image attention, body-part conditioning, weak labels, patch pooling, multi-view MIL, joint classification and fracture. Public code and abstracts were eligible for prior-art assessment even when they could not establish peer-reviewed performance.

| Record | Consequence |
|---|---|
| [MURA Fusion, public implementation](https://github.com/srhn45/mura-fusion) | Its README describes region-specific attention for spatial pooling inside each image and across views, and per-category classification. This is direct precedent for feeding region identity into the patch scorer. Record the reviewed code revision at implementation. |
| [HAMIL-Net journal article](https://pubmed.ncbi.nlm.nih.gov/37948284/) and [conference abstract](https://archive.rsna.org/2022/92200000.html) | Body-part recognition and hierarchical attention over orthopedic views and regions precede this project. MultiBoneX supports single-image evaluation without reliable multi-view study linkage. |
| [Anatomy-aware MIL for rheumatoid arthritis scoring](https://ora.ox.ac.uk/objects/uuid:aeacebaf-6be4-451f-83c4-376e38ac500c) | Anatomical patch selection and weakly supervised pooling on radiographs also have precedent in a different endpoint, with joint localization. |
| [FAD-MIL](https://www.nature.com/articles/s41598-026-44675-2) | A strong fracture-specific comparator combines global and local features. Report its V2 adaptation separately from the original FracAtlas result. |

The contribution to test is whether a shared, region-conditioned patch scorer and probabilistic integration over candidate anatomies improve status discrimination under incomplete anatomy certainty. The factorization is the probability chain rule. The experiments must distinguish benefits from conditioning, parameter sharing and handling uncertainty. A positive shared-attention comparison establishes only the first part. The strongest potential paper is a reproducible comparison plus evidence across cohorts. No acceptance probability or priority claim is supported.

### Additional primary-design comparator

Add **B7**, a single-image adaptation of MURA Fusion's category-specific spatial pooling. Use the same B3 tap, tokens, learned anatomy predictor, conditional status heads, optimization and joint output as P. Give each candidate region an independent gated attention scorer. Compute all candidates and use exactly the same anatomy marginalization as P. Also score hard routing on the same checkpoints. Document the switch from supplied category to predicted anatomy, removal of cross-view fusion, and any encoder or normalization differences. Include parameter counts and a width-matched run if capacity could explain the effect. This arm tests independent regional scorers against a scorer that shares parameters across anatomical queries. B7 is an adaptation; reported scores from the original code are outside the V2 comparison.

**Budget:** retain six existing baselines, add B7 and P, yielding eight systems and 24 main fits at seeds 17, 41 and 73. B5 versus P remains the prespecified primary contrast. B7 versus P is the nearest-design comparison and determines how narrowly to interpret a gain. Start with B4/B5/P for smoke and pilot work, then run B7 in development before committing to the full matrix. Tuning and additional ablations consume separate GPU time. Time one epoch before estimating session count.

### Implementation choices to freeze

Use the same grayscale conversion, padding, feature tap and weights across comparisons. Suggested starting settings are 128 projected feature channels, 32-dimensional region embeddings, a 64-unit attention scorer, effective batch 32, uniform image sampling, no initial class weighting, AdamW at 0.0003, weight decay 0.0001, cosine decay over 30 epochs, early stop after 5 epochs without improvement in validation macro within-region AUROC. Save the earliest checkpoint in a tie. Use a validation-only common alternative learning rate of 0.0001 if optimization fails under a predeclared equal budget. Standardize augmentation with rotation within 5 degrees and contrast factor 0.9–1.1. Evaluate deterministic unaltered images. Log actual package versions, seed, GPU, input digest and optimizer-update count. Use ImageNet-only initialization for the primary comparisons to minimize upstream radiograph pretraining overlap.

One training iteration: encode image → obtain local tokens and global anatomy logits → pool tokens conditioned on each of 11 candidate region embeddings → compute 11 conditional status logits → gather the annotated region for binary cross-entropy → add region cross-entropy → backpropagate. During inference compute the positive marginal across all 11 regions. A provided true region may be used only in a labeled diagnostic comparison. The attention probabilities normalize across locations. Anatomy probabilities normalize across regions.

### Visualization and operational verification

Create a primary paired-effect forest plot and separate validation learning curves, ROC and precision–recall curves, calibration, binary and 11/22-class confusion matrices, and a comparison of attention overlays. Optional Grad-CAM uses the predicted positive marginal as target and a named encoder layer. Label each attention overlay by the regional query. Sample examples using a frozen rule across true positives, false positives and false negatives. Show both maps at identical display settings. Grad-CAM and attention describe model behavior; evaluating fracture localization requires separate spatial ground truth.

Download **every experiment's best.pt** and executed notebook into the local run archive. Retain last.pt with optimizer, scheduler, scaler, epoch and RNG state for resumable jobs. Archive the exact launcher, executed notebook, resolved config, log, split fingerprint, predictions, checksum list and saved Kaggle version URL. Verify best.pt by reload and prediction agreement. Maintain a second versioned copy of the archive. Commit source, launcher, scrubbed executed notebook and compact result receipt to the project repository. Keep large binaries locally and in versioned artifact storage referenced by SHA-256. Preflight and evaluation-only runs refer to their input checkpoint or record “no training” in place of best.pt.

Planned workflow:

~~~mermaid
flowchart LR
  A[Local config and launcher] --> B[GitHub source commit]
  B --> C[Kaggle notebook checks out SHA]
  C --> D[Save Version and Run All]
  D --> E[Archive outputs and executed notebook]
  E --> F[Local hash check and checkpoint reload]
  F --> G[GitHub results receipt and tracker]
~~~

**Decision:** retain a conditional pilot recommendation. Strong support requires stable positive-status performance versus shared attention, an explained result versus independent regional scorers, valid clean splits, and clear uncertainty. Null results remain informative for the comparative question. Record manuscript claims after the frozen evaluation.
