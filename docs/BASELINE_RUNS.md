# Development baselines • 15 December 2026

## Launch order

Each launcher is a separate private Kaggle job. Attach only the same MultiBoneX version as the split run, use one GPU and enable internet for the GitHub checkout and official ImageNet weights. Import, Save Version and Run All. The jobs are independent. Start the attention run first if GPU time is scarce.

| Notebook | Experiment |
|---|---|
| [03a_cbam22](../notebooks/03a_cbam22.ipynb) | EfficientNet-B3 with channel and spatial attention. Matched V2 adaptation of the 22-class architecture. |
| [03b_flat22](../notebooks/03b_flat22.ipynb) | Same encoder and joint output, no attention module. |
| [03c_binary](../notebooks/03c_binary.ipynb) | Same encoder with direct positive/negative supervision. |

The launchers pin [training revision f8e09c3](https://github.com/nithoukhan1/MultiBoneX/commit/f8e09c3dca165d97d091869836b54f655255d33a) and verify script and ImageNet weight hashes. They use the V2 metadata to reconstruct the split. If the metadata are absent, mount the output of job 01 and set MANIFEST to the path of V2_split.csv. A different digest stops the run.

## Pilot split decision

Use the conservative manifest 7bea5dfc28d475c1d085c530a9a117f4e6e7edfb0bb927c90fd544cf5e267fc8 for every seed-17 development comparison. The two saved runs produced the same image tree and split as the local checks. There are 7,306 training and 1,826 validation images. The 3,066 official test images remain closed. Every label has development support. Split assignment is at the connected-component level using all supplied similarity links. This controls the known links but does not verify patient separation.

After holding aside 8,644 offline augmented files, 875 of 10,007 remaining development files were linked directly or transitively to the official test set. The exclusions were uneven. For hand, 236 of 744 negative images (31.7%) and 80 of 888 positive images (9.0%) were set aside. The retained hand-positive fraction rises from 54.4% to 61.4%. Report this selection effect. Keep the conservative rule for the pilot. Audit uncertain links by image identity before formal confirmation and prespecify a sensitivity analysis. Never restore cases based on validation or test scores.

## Run parameters and interpretation

ImageNet B3, 224 pixels, full fine-tuning, batch 32, mixed precision, AdamW at 0.0001, weight decay 0.0001, cosine decay over 35 epochs, patience seven. Training uses rotation up to five degrees and contrast factors 0.9–1.1. Validation is deterministic. Checkpoint selection uses the equally weighted mean of 11 within-region validation AUROCs. No run selects a model using BoneFract or the V2 test set.

The two joint baselines compare the winning joint class with the sum of positive probabilities, provide the four error categories and report validation-only operating points. Binary-only performance cannot be used to claim joint classification performance. These runs are development baselines only. No direct superiority comparison with published V1 scores is warranted.

## Save all outputs

Retain the executed notebook, saved-version URL, dataset version identifiers, complete output ZIP and log. Each run directory contains best.pt, last.pt, validation_predictions.csv, config.json, history.json, metrics.json and checksums.json. Keep predictions and weights private. Require VERIFIED DEVELOPMENT RUN at the end. On interruption, a prior matching last.pt with best.pt alongside it can be supplied as RESUME. Restart in a fresh session with the same code, seed, environment and config.

## Engineering evidence

The supplied Kaggle T4 smoke test passed all three backward checks, achieved 22/22 cached-feature memorization and reloaded its temporary checkpoint. Zero validation or official test images were used. The separate Kaggle file check reported a PNG verification SyntaxError on the excluded BoneFract training pelvis file. Pixel equality is unknown. It is outside these runs.

All three pretrained paths were exercised locally on a reduced training-only fixture, 44 fit and 22 held-aside training cases. This included a CBAM stop and restart, validation plumbing and checkpoint reload. Quick tests used batch eight and zero workers, with no study performance reported. Full Kaggle execution and the 32-image workload remain to be verified.
