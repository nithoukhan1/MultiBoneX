# Using the complete MultiBoneX V2 release without tuning on the test set

**16 December 2026 · Dataset audit and proposed experiment schedule.** This extends the [Phase 08 review](../wide/README.md). The previous 21 runs remain exploratory. No split was replaced, no new training launched and no test predictions generated. The [earlier confirmation draft](../../docs/CONFIRMATION_PLAN.md) still needs revision and a dated lock before any test scoring.

## What the release provides

The [V2 release](https://doi.org/10.6084/m9.figshare.29936561.v2) contains 18,651 files in train_val and 3,066 official test images. The included README requires a researcher-defined validation split. Its Data_Augmentation_Methodology.md distinguishes filename prefixes from confirmed parentage. The augmentation example script describes a source manifest, but we did not find a complete historical mapping for these files. The manifest and measured counts take precedence over a contradictory sentence in section 6 of the augmentation note.

The development partition has 10,007 unprefixed files and 8,644 carrying aug_. These are file counts. Neither the number of patients nor the number of independent acquisitions follows from them. Our pilot used new small rotations and contrast changes on the training side only.

[Ahmad et al., sections 3 and 4](https://www.mdpi.com/2075-4418/16/17/2841) reported a random split of 19,278 V1 development files into 17,350 training and 1,928 validation files, plus 3,280 test files. They compared seven backbones with conventional, extra Squeeze-and-Excitation and Convolutional Block Attention Module configurations. V2 differs in membership, resolution history and test size. Using its entire development partition does not reproduce V1. Our matched CBAM implementation uses both mean and maximum channel pooling. The paper describes average pooling in its channel stage. Label ours an adaptation. For exact architectural sensitivity, add a paper-described variant or document access to authors' code.

The existing local V1 inventory has 102 distinct byte hashes shared across the development and test partitions, affecting 218 development and 133 test files. This observation concerns the local release only. It does not determine membership in the authors' actual training sample or the effect on their reported results. The V2 inventory has zero shared byte hashes and zero shared decoded grayscale identities at matched dimensions.

## How 875 was derived

The V2 report lists 3,442 candidate perceptual-hash pairs, including 812 cross-partition pairs at Hamming distance at most six. Candidate edges indicate similarity only. Construct an undirected graph with every file as a node. Starting at the 3,066 official test nodes, follow candidate edges and count distinct reachable development nodes.

| Distance from test partition in graph edges | Unprefixed development files |
|---|---:|
| One edge | 538 |
| Two edges | 228 |
| Three edges | 73 |
| Four edges | 25 |
| Five edges | 10 |
| Six edges | 1 |
| Total | 875 |

The 812 direct pairs involve 349 distinct test images, 538 unprefixed development files and two prefixed files. Five prefixed files are reachable in all, already counted in the 8,644. None of the 875 relies exclusively on a path through a prefixed file. The three largest components alone remove 175, 124 and 122 unprefixed files. Of the 812 pairs, 333 disagree on status and 57 on anatomical region. Such disagreement can arise from false matches or heterogeneous labels. It cannot verify image identity.

Rebuilding the graph at maximum distance two, four and six yields 36, 189 and 875 linked unprefixed files respectively. The large change is evidence of dependence on the rule. It does not establish a correct threshold. Do not choose a threshold after seeing test performance. Hand loses 236 of 744 negatives and 80 of 888 positives. Report the shift. With the current development split simply restoring 875 files also risks breaking train-validation grouping. Recompute groups before changing any split.

See [threshold sensitivity](distance_sensitivity.csv), [regional counts](by_region.csv) and [inventory summary](summary.json).

## What adding every offline file could change

All 18,651 development files were checked against the release hashes. Byte signatures identify 8,644 JPEGs among prefixed files and four JPEGs plus 10,003 PNGs among unprefixed files. Only three test paths have a .jpg suffix in the manifest. The four lower-limb regions account for 5,490 of 8,644 prefixed files. Foot has only 135 unprefixed files versus 1,419 prefixed files. Wrist positives have 401 of 881 prefixed files (45.5%), compared with 48 of 888 wrist negatives (5.4%). Hand has 144 prefixed negatives and zero prefixed positives.

The model reads decoded pixels. It never reads filenames as features. Compression and transformations could leave pixel cues associated with status. [Research on shortcut learning](https://www.nature.com/articles/s41746-024-01118-4) motivates testing this possibility. The association alone cannot establish reliance on a shortcut. See [measured development formats](development_formats.csv).

Four supplied candidate edges directly link prefixed files to the current validation partition. Two have matching anatomy and status. A separate development-only scan compared same-label prefixed files with validation images using local SIFT features, geometric alignment, at least eight inliers and aligned intensity correlation of at least 0.97. It flagged two wrist files matching one validation image at 0.9766 and 0.9732. A second search allowing reflection and affine transformations found no qualifying lower-limb pairs under its own criteria. The screens are exploratory, with unknown sensitivity and specificity. They neither recover complete parentage nor rule out other overlap. Avoid adding all prefixed files to the current training split while continuing to use its validation scores for checkpoint selection.

## Proposed two-stage evaluation

**Development.** Keep the existing 7,306 training and 1,826 validation images for model selection and comparable experiments. Keep the 3,066 test files out of training, stopping, calibration, architecture choice and comparison until the final lock. Before any full refit, inspect high-priority links for image identity only, independently of classifier performance. Use existing metadata first. Record confirmed, rejected and unresolved matches. A confirmed development copy of a test case compromises independence. Document and quarantine confirmed copies in the protected analysis. If necessary retain the complete-release result as a descriptive sensitivity analysis only. Avoid patient-level claims. [CLAIM 2024 items 19–20](https://doi.org/10.1148/ryai.240300) support documenting the split, unit of independence and systematic differences.

**Final refits.** Select models and schedules in development and freeze them. Reinitialize each model from its original pretrained weights. For a complete-release benchmark refit on all 18,651 development images. No validation-based stopping during these refits. Use a prospectively fixed final checkpoint. Evaluate all locked variants together once on the same 3,066 test images. The former validation images now contribute to fitting and cannot provide unbiased validation estimates for the refits. Preserve the original 12 checkpoint results as a distinct cohort of models if included. Do not mix their scores with refit scores.

| Refit set | Development files | Purpose |
|---|---:|---|
| Conservative unprefixed | 9,132 | Refit on the original eligible development images including former validation |
| All unprefixed | 10,007 | Isolate reinstating the 875 under unchanged augmentation policy |
| Full released development | 18,651 | Measure adding the 8,644 prefixed files with all unprefixed images retained |
| Optional graph-filtered full set | 17,771 | Exclude 875 unprefixed plus five prefixed linked files. Remaining file ancestry is still uncertain. |

A minimum design for separating the two data changes is three refit sets × two pooling methods × three seeds = 18 refits. Add plain EfficientNet-B3, extra Squeeze-and-Excitation and CBAM on the full data for nine additional runs. Include all planned runs independent of validation ranking, or specify the selection rule before launching. A single comparison of the old validation score to a full-data test score cannot estimate any data effect.

For data-policy contrasts equalize optimizer steps, effective batch size, learning-rate trajectory, preprocessing and sampling rules. One way is to fix the common step count from pilot histories before refitting, ensure at least one complete pass through the largest set and cycle shuffled smaller sets. Report both updates and images seen. Check that every development file is covered. Use a fixed threshold such as 0.5 for refit threshold-based secondary outcomes or a fully prespecified development-only rule. No test-based calibration.

## Parallel work plan

1. **First wave.** Run plain EfficientNet-B3, EfficientNet-B3 with an additional Squeeze-and-Excitation block, direct binary EfficientNet-B3 and hierarchical classification with uniform local pooling. Start with one matching seed each for engineering checks. Complete seeds 17, 41 and 73 for all four regardless of ranking. This is 12 new runs. Preserve the original seed-17 mixed-precision pilots separately.
2. **In parallel with that wave.** Implement adapters for DenseNet-121, ConvNeXt-Tiny, ResNet-50 and Swin Transformer Tiny. Check spatial shape, channel order, trainable gradients, paired batches and checkpoint reload. Use comparable spatial resolution and the same 128-channel local projection within each backbone. Check the Swin feature layout explicitly. Pilot memory usage, document effective batch size, precision and any deviations. Existing EfficientNet-B3 includes internal channel recalibration, so label its SE comparator as an added block.
3. **After common checks.** On each additional backbone compare plain 22-class classification, added SE, CBAM, wide shared attention and independent regional attention for all three seeds. This is 60 further fits. The primary backbone comparison is independent minus wide on the same backbone. Compare these paired gains across backbones as well as raw scores. Do not average a successful subset of backbones.
4. **Mechanism checks.** Reuse uniform pooling, averaged maps and wide shared attention. Test removal of learned region embeddings by supplying constant zeros of the same dimension to the status classifier. Report that active capacity changes. Three new seeds. Investigate dependence on JPEG cues with a predeclared, paired validation re-encoding stress test using identical settings on all cases. Interpret sensitivity as robustness to perturbation. Include status-only errors, map reassignment, small-region influence and negative pilot results. No localization claim.
5. **External evaluation.** After the internal design and analysis are fixed, review BoneFract overlap, source status definitions and eligible anatomical groups separately. No external cohort is presumed independent.

The full suggested development expansion totals 75 new fits before any final refits. These are planned runs, not completed experiments. For a lower-cost first pass, prioritize the two pooling configurations for every backbone before running the three conventional variants on the four new backbones.

## Scientific decision

Primary mechanism question — Does independent pooling improve the mean of eleven within-region status AUROCs relative to shared pooling? Keep the previously proposed requirement for both matched EfficientNet-B3 shared controls if making that joint claim. Identify which checkpoint set the claim applies to. Treat new architectures and policy effects as secondary unless a revised plan explicitly allocates confirmatory comparisons. For the full-release benchmark also report 22-class accuracy and macro F1 alongside binary status performance. Use the same paired resamples of image families, publish regional support and seed results, and describe uncertainty limitations. Add a sensitivity analysis excluding the directly flagged test subset if locked beforehand, reporting affected case counts and the population change.

A stronger paper would measure whether a consistent within-backbone gain survives different data policies. A small or inconsistent difference is informative. Use benchmark-specific wording and avoid a state-of-the-art claim based only on a larger nominal sample count. Do not choose the best protocol after seeing test results.

## Reproduction

Run from the study directory with the original local files, saved inventory CSVs and verified job 01 manifest. Candidate identities stay under the private artifacts directory. The first script reads development bytes and previously recorded test metadata only. Both registration screens read development images only.

~~~text
python scripts/audit_split_policy.py
python scripts/audit_aug_validation.py
python scripts/audit_lower_limb.py
~~~
