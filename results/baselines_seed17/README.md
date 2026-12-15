# MultiBoneX V2 • seed 17 development results

Three independent EfficientNet-B3 runs used the same 7,306 training and 1,826 validation images. There were 895 positive and 931 negative validation labels. Each model's checkpoint was selected using the same 11-region mean AUROC used for reporting. No official test image was scored. This is a development comparison with one seed.

| Model | Best epoch / run | Mean regional AUROC | Overall AUROC | Joint accuracy | Joint macro F1 | Anatomy accuracy |
|---|---:|---:|---:|---:|---:|---:|
| 22 classes with convolutional block attention | 7 / 14 | 0.8780 | 0.8599 | 75.74% | 74.43% | 98.80% |
| Plain 22 classes | 22 / 29 | 0.8755 | 0.8648 | 78.92% | 77.52% | 98.85% |
| Direct binary | 24 / 31 | 0.8662 | 0.8609 | — | — | — |

[Model scores](models.csv) · [Regional counts and operating errors](regions.csv) · [Paired differences](paired.csv)

## What the comparison tells us

The 22-class attention model led the primary metric by 0.00257 over the plain 22-class model. The descriptive 95% paired bootstrap interval was −0.01326 to +0.02001. All three pairwise intervals include zero. We resampled the 1,547 supplied similarity families with replacement in matched draws. We retained 3,000 complete draws and excluded draws missing a status in a region. These intervals reflect case sampling conditional on the selected checkpoints. Neither training-seed uncertainty nor selection bias is covered. Image families need not be distinct patients.

The attention model's advantage in the foot subgroup was 0.0966, based on just 16 positive and 11 negative cases. Removing foot as an exploratory influence check changes the average difference to −0.0068. Keep all eleven regions in the primary endpoint. Wrist had the lowest AUROC in every model, ranging from 0.7220 to 0.7262 on 92 positive and 157 negative images.

Using the winning joint class, the attention model got anatomy right in 362 of 366 false negatives. The plain model did so in 237 of 240. The error pattern motivates testing earlier conditioning. High anatomy accuracy already makes this pattern likely. It does not establish that pooling caused the errors.

## Thresholds matter

At a fixed 0.5 cutoff on summed positive probability, the attention model missed 365 positives and generated 61 false positives. At its validation-selected cutoff, this became 224 and 186 respectively. The plain model went from 239 and 130 to 200 and 184. Summing positive probabilities at 0.5 changed only two classifications for attention and one for the plain classifier relative to the winning class.

| Model | Validation cutoff | Sensitivity | Specificity | False negatives | False positives |
|---|---:|---:|---:|---:|---:|
| 22 classes with attention | 0.1461 | 74.97% | 80.02% | 224 | 186 |
| Plain 22 classes | 0.1772 | 77.65% | 80.24% | 200 | 184 |
| Direct binary | 0.2266 | 77.88% | 80.13% | 198 | 185 |

Cutoffs maximize validation sensitivity subject to at least 80% specificity and were evaluated on that same set. They are descriptive operating points. Do not select or calibrate thresholds on the official test. All positive and negative labels refer to the supplied dataset status.

## Verification and next experiment

Executed code matched the intended launchers. ZIP integrity, six artifact digests per run, split and label alignment, metric recomputation and checkpoint selection were verified. The two extra top-level files in the first two archives came from earlier diagnostics and were excluded. Local replay on 1,826 validation images per run reproduced all winning classes and primary AUROCs. Maximum absolute probability discrepancy across the models was below 0.000005.

Keep both joint models as comparators. The prespecified primary pilot comparison is early versus late anatomy within two otherwise matched models, with ranking disabled. A secondary comparison measures whether ranking helps one architecture more. These results establish no architectural superiority or verified fracture-detection performance.
