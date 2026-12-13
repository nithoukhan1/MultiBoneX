# Anatomy-conditioned multiple-instance learning on MultiBoneX V2

See the [dated protocol supplement](PROTOCOL_SUPPLEMENT.md) for the closest implementation, the additional comparator and checkpoint archiving.

**Working title:** *Anatomy-Conditioned Multiple-Instance Learning for Joint Region and Abnormality-Status Classification on MultiBoneX V2*

## Research question and scope

A training image says which body part is visible and which status its source assigned. It gives no coordinates for the finding. A global representation can recognize a wrist while missing small details relevant to status. Pooling patches can preserve useful detail, but a single rule may emphasize different structures poorly across regions. We ask whether giving the pooling operation an anatomical context improves status discrimination within regions. This is a hypothesis about classification. A positive label can represent a source-defined abnormality, and in some sources a study-level label was inherited by individual views. A positive image can therefore lack a visible focal lesion.

**Supervisor pitch.** “The previous MultiBoneX study showed that one model could classify 22 combinations. I want to understand whether recognizing the body part can help the model read the local features of the same X-ray. I will compare two models with the same anatomy information. One combines local features before it uses that information. The other lets anatomy guide the combination. Both will be tested on exactly the same cases.”

**Primary hypothesis:** the proposed pooling increases mean within-region binary AUROC over shared attention pooling with the same anatomy-specific classifiers. Preselect a practical improvement of 0.02 absolute macro-AUROC as a planning benchmark, subject to explicit revision before training. Report estimates and intervals even if the target is missed. Joint macro-F1 is the key secondary endpoint. The labels directly supervise anatomy and status. Weak supervision applies to learning local evidence. Neither a lesion box nor a patch diagnosis is a training target. This project needs no new clinical annotations.

## Data and split policy

Use [V2](https://doi.org/10.6084/m9.figshare.29936561.v2) for all main runs. It has 21,717 images at 224 × 224, with 18,651 development and 3,066 official test images. All 11 regions have both statuses. The development set has 10,007 unprefixed files and 8,644 aug_-prefixed files. The earlier local audit matched every V2 image to the supplied SHA-256 manifest. Generic filenames, incomplete patient linkage and possible near duplicates limit independence claims. The detailed similarity table listed 812 cross-partition candidate pairs. Similarity is a review signal.

1. On the Kaggle mount, enumerate the tree and match paths, byte sizes and hashes to the pinned release manifest. Save partition × anatomy × status × prefix × format counts, readable image counts and any mismatches. Separate supplementary images from the actual dataset subtree.
2. Primary development uses **unprefixed development images** to avoid unknown historical augmentation parentage. Prefix absence is an inventory convention. Use all eligible official test images for the main evaluation. Run a full-development sensitivity experiment only when historical derivatives can be excluded from the validation families conservatively. State coverage if a safe linkage is incomplete.
3. Use documented patient/study IDs if reliable. Otherwise group verified copies/derivatives and conservatively handle ambiguous similarity candidates. Have a named reviewer record decisions on image identity only, without making clinical judgments. Group or quarantine unresolved close development pairs according to a frozen rule. Never infer patient identity from perceptual similarity.
4. Split development approximately 80/20 train/validation, balancing the 22 labels subject to keeping groups whole. Record actual counts, IDs, grouping evidence, seed and manifest digest. Keep known development relatives of official test images out of fitting and checkpoint selection and log exclusions. Preserve the official test population. Define a secondary evaluation excluding ambiguous cross-split candidates before predictions. Never select exclusions by model errors.
5. Keep all model/threshold choices inside development. Optionally use grouped validation folds as a stability check for shortlisted methods. No combining V1 and V2 as independent cohorts. V1 serves only as historical context unless separately reproduced.
6. Convert images to a common tensor with deterministic grayscale handling, including a documented alpha-compositing policy verified on RGBA samples. Inspect borders and padding. Use native resolution, normalize consistently for pretrained weights, fit any dataset statistics on training. Apply modest training-only transforms after splitting, with no anatomy-altering crop. Start with small rotations and contrast jitter and record exact ranges. Evaluate unaltered images.

## Architecture

~~~mermaid
flowchart TD
    X[Single radiograph] --> E[Shared CNN encoder]
    E --> G[Global image representation]
    G --> A[11 body-region probabilities]
    E --> T[Spatial grid of local feature vectors]
    R[11 learned region embeddings] --> P[Region-specific attention over grid cells]
    T --> P
    P --> V[11 pooled local representations]
    V --> B[Positive probability for each candidate region]
    A --> J[Multiply to form 11 by 2 joint distribution]
    B --> J
    J --> Y[Binary status by summing across regions]
    J --> C[22-way joint prediction]
    A --> Z[11-way anatomy prediction]
~~~

**1. Encoder.** Start with ImageNet-initialized EfficientNet-B3. Tap a stride-16 stage for a nominal 14 × 14 grid at 224 pixels, verify dimensions with the actual implementation, and use the final pooled stage for anatomy. Use the same taps and initialization in matched arms. A grid cell summarizes a receptive field that can overlap its neighbors. “Patch” here means this local feature, without extracting 196 independent X-ray crops.

**2. Anatomy head.** A linear layer and softmax produce g[r] = P(region r | image). The true region supervises training. At inference the model only receives pixels.

**3. Region-conditioned pooling.** Project a cell vector h[i] to a common embedding. For each candidate region r with a learned embedding e[r], compute a score s[r,i] = vᵀ tanh(W h[i] + U e[r]). Normalize scores over cells with softmax to obtain weights a[r,i]. Form z[r] = sum_i a[r,i] h[i]. The nonlinearity allows the region to change relative cell scores. Adding a region-specific scalar after the scoring operation would cancel in the spatial softmax. Compute all 11 candidates in parallel. Anatomy probabilities combine candidates downstream. This avoids selecting a single region early.

**4. Conditional status head.** Use a shared binary classifier on [z[r], e[r]] to produce q[r] = P(positive | r, image). Include the same embeddings in the shared-pooling control’s status head. This prevents access to region identity alone from explaining a gain.

**5. Three outputs from one distribution.** Joint positive probability for r is `g[r] × q[r]`. Joint negative probability is `g[r] × (1 − q[r])`. They sum to one over the 22 combinations. Binary positive probability is the sum of all 11 positive entries. Report anatomy argmax, binary at a validation-selected threshold and joint argmax using the named rules. Coherent distributions can have different marginal and joint argmax decisions.

**6. Training.** For a training example labeled (r,y), use L = −log g[r] + BCEWithLogits(status_logit[r],y). This is the joint negative log-likelihood. It supervises the correct region’s branch. Gradients also update the shared encoder and scorer. No extra loss is needed for the algebraically derived joint label. Patch attention has no direct lesion supervision. Example: g[wrist]=0.90, q[wrist]=0.80 gives wrist-positive=0.72 and wrist-negative=0.18. Overall positive probability also includes the other ten branches.

## Implementation and qualification

Build in Python/PyTorch. Separate image indexing and splits, model blocks, training, metrics, and plotting. Config files specify every arm. A Kaggle notebook calls the same command-line entry points that local smoke checks use. Notebook cells should not contain an independent training implementation.

- **Contracts:** input [B,3,224,224], tokens [B,N,D], anatomy [B,11], attention [B,11,N], conditional logits [B,11], joint [B,11,2]. Save explicit class order in the checkpoint. Start D=128. Use log-softmax and binary cross-entropy with logits for numerical stability.
- **Smoke checks:** test every region/status index including batch size one, confirm branch gradients, sum of attention per region and joint probabilities, inferred marginal identities, checkpoint reload parity, absence of label/path/prefix in model input, and overfitting a small balanced training fixture. Toy attention maps must change across cells when embeddings change. Inspect class-index alignment after reload.
- **Starting recipe:** ImageNet B3, AdamW, learning rate 0.0003, weight decay 0.0001, effective batch 32, maximum 30 epochs, patience 5 using the primary validation metric for status-capable arms, mixed precision after a numerical smoke check. Allow a common development-only learning-rate grid of 0.0001 and 0.0003 with equal budgets. Freeze scheduling, augmentation, checkpoint criterion and initialization policy before full runs. Report measured GPU time and resources. Download encoder weights once and verify their digest.
- **Family of comparisons:** same inputs, optimizer-update budget, checkpoint rule, splits and pretrained weights wherever compatible. Log parameter counts and inference latency. Match the proposed scorer’s capacity with a shared scorer of similar size, or add a width-matched control and show the counts. Use the pooled binary probability for end-to-end scoring of all joint models. A ground-truth-region diagnostic is an explicitly labeled secondary experiment.

## Baselines and experiments

**Seven reference models and one proposed model.** The strong disease-specific comparison complements the precise mechanism control. None of the quoted literature scores substitutes for a V2 rerun.

| ID | Model | What the comparison tests |
|---|---|---|
| B1 | Binary-only B3, global pooling | How much status prediction gains from the more complex tasks. Produces binary scores only. |
| B2 | Flat B3 with 22-way softmax | Value of the structured representation. Derive binary and anatomy by marginalization. |
| B3 | Flat B3 + CBAM, 22-way, adapted from Ahmad et al. | Closest published MultiBoneX benchmark, evaluated under the new V2 protocol. Document all changes from V1. |
| B4 | Factorized anatomy/status heads, whole-image pooling | Value of hierarchy and region-specific decisions without local selection. |
| B5 | Generic attention MIL shared across regions, same factorized heads | **Primary comparator.** Both models know region identity in the status head. Only the proposed model gives region identity to the patch scorer. |
| B6 | FAD-MIL-style dual-stream patch aggregation with shared encoder | Comparison to a published fracture-oriented weak supervision method. Document assumptions and deviations. Label it adapted, and evaluate its supported binary endpoint. |
| B7 | Independent region-specific spatial attention, single-image adaptation of MURA Fusion | Closest implementation control. Match routing, classifier, and backbone with P. |
| P | Proposed pre-pooling region conditioning, factorized outputs | Primary contrast P minus B5. B2/B3 provide historical task alignment. |

| Stage | Runs to carry out | Decision or evidence |
|---|---|---|
| 0. Data and engineering | Kaggle integrity run, split freeze, image inspection, small smoke run per model | Catch metadata leakage and index errors before GPU runs. |
| 1. Development pilot | B4, B5, P at one paired seed; examine learning curves, regional errors and attention saturation | If P cannot distinguish regions or learn status, diagnose on development only. |
| 2. Main comparison | B1–B7 and P, three matched training seeds e.g. 17, 41, 73 | 24 main training runs. Pilot runs count only if the final protocol is identical and the inclusion rule is written before reviewing outcomes. |
| 3. Component checks | P with a shared embedding for pooling; width-matched B5 if needed; hard routing vs soft marginalization on same checkpoint; compare predicted vs known region as diagnostic | Check whether region conditioning and probabilistic routing explain differences. Identical reparameterizations need no redundant training. |
| 4. Shortcut and stability checks | Paired P/B5 with matched online augmentation; prespecified alternative split/fold where feasible; compare border-only control and attention concentration on padding; sensitivity excluding ambiguous duplicate candidates | Test dependence on processing, split and borders. P/B5 comparisons use matched conditions. Repeat shortlisted training contrasts across seeds. |
| 5. Locked internal test | Before opening results freeze checkpoints, thresholds, metrics, exclusions, and primary contrast. Score each final model once per seed and retain prediction files | Include all seeds, classes, failures and confidence intervals. |
| 6. External transfer | Freeze P and B5. Example public cohort: [GRAZPEDWRI-DX](https://www.nature.com/articles/s41597-022-01328-z). Audit provenance/overlap, patient IDs, views, and explicit positive and reliable negative status. Prespecify negatives; an absent box requires verified annotation coverage. Apply the same preprocessing and report eligible counts. | Wrist-specific pediatric fracture transfer with existing expert labels. If negatives are ambiguous, limit analysis to documented labels and name the resulting endpoint. FracAtlas, MURA, LERA and HBFMID are upstream contributors and require exclusions before any independence claim. |

**Pilot gate:** examine the paired development difference and its case mix. Proceed with the full mechanism paper if a repeatable gain over B5 is plausible, is practically meaningful, and survives a basic leakage and capacity check. Small or unstable differences warrant reporting uncertainty and simplifying the claim. Never promote an ablation to primary after viewing the test results.

## Evaluation and analysis

- **Primary:** for each true region, rank cases by end-to-end P(positive | image). Compute binary AUROC within that region and average the 11 AUROCs equally. True anatomy is used for subgroup reporting only. Primary effect is P minus B5. This resists inflation from easy region recognition or large regions.
- **Status:** report overall and per-region AUROC, average precision with positive prevalence, sensitivity, specificity, F1 and balanced accuracy. Choose one operating threshold per model/seed on validation, e.g. highest sensitivity satisfying specificity ≥0.80 with a deterministic tie rule. Freeze for test and external evaluation and show achieved specificity. Report an additional calibration plot and Brier score.
- **Anatomy and joint outputs:** 11-way accuracy and macro-F1; 22-way accuracy, macro-F1, macro-recall, per-class support and multiclass MCC. Use one explicit class order. Record wrong anatomy only, wrong status only, both wrong, and both correct based on decoded joint predictions. Binary-only comparators have inapplicable cells.
- **Precision:** use at least 2,000 paired bootstrap replicates of the same evaluation units for each comparison. Resample patients when known, otherwise verified families or images, keeping all family members together. Average the paired effect across matched seeds within a resample; also report each seed and between-seed variation. Track invalid region/class resamples and report the rule and count. Avoid treating model seeds or derived variants as new patients. Small groups such as knee (21 positive V2 test images) warrant wide intervals. Subgroup analyses are exploratory.
- **Reporting:** present absolute percentage-point differences, intervals and denominators. Keep V1 published results in a historical column. Never infer a V2 gain by subtracting a V1 number. Review model failures and distribution shifts by region, label, encoding and augmentation indicators. Report uncertainty where source and patient identity remain unavailable.
- **Efficiency:** benchmark inference at fixed precision, batch size and accelerator including warmup, synchronization and timing definition. Record parameter count and GPU memory so the 11 attention queries can be costed.

## Figures and tables

1. Architecture with tensor shapes, one image, 11 queries, spatial pooling and three outputs. Include the B5/P difference in a small inset.
2. Flow diagram recording release totals, development exclusions, group construction and train/validation/test counts. A region × status table should expose the small cells.
3. Forest plot of paired P−B5 AUROC differences by anatomy, then macro average, with 95% intervals and n+/n−. Also report the whole test population.
4. Baseline table with status, anatomy, joint metrics and compute. Plot blank/inapplicable entries explicitly. Pair it with the ablation table and validation learning curves.
5. Normalized 22-class confusion matrix in anatomy/status order, plus counts; binary precision–recall and calibration curves for P and B5.
6. Same-image attention comparison between B5 and P on prespecified true positives, false positives and false negatives. Use identical display scaling, label uncertainty and cropping. Show maps as model attention. Lesion localization claims require independent spatial annotations, a defined mapping from grid to image and quantitative testing.
7. Separate external cohort table and wrist-specific comparison, if obtained. Preserve cohort differences, prevalence and uncertainty. Save plotting input tables next to the generation commands.

## Deliverables for the manuscript

A frozen protocol and split fingerprints, literature comparison, reusable training implementation, versioned executed notebooks, a complete run ledger, compact prediction tables where permitted, model cards with label scope and failure modes, publication figures generated from verified outputs, and a CLAIM-aligned methods and limitations section. See [operations](RUNBOOK.md) and [tracker](TRACKER.md).
