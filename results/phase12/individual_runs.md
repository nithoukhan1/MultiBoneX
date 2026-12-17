# Phase 12 individual runs

All values refer to validation. Each row uses the checkpoint selected by mean regional AUROC. Best / end gives the selected and final training epochs. Differences in the notes use percentage points and same-seed references.

## 12A · ConvNeXt-Tiny · Wide shared attention

| Seed | Best / end | Regional AUROC | Joint macro F1 | Joint accuracy | Brier | Minutes |
|---:|---:|---:|---:|---:|---:|---:|
| 17 | 13 / 20 | 86.91% | 76.43% | 77.60% | 0.1852 | 71.5 |
| 41 | 5 / 12 | 85.91% | 74.45% | 75.58% | 0.1734 | 42.2 |
| 73 | 10 / 17 | 86.60% | 73.16% | 76.62% | 0.1881 | 59.8 |

- **Seed 17.** Moving from 14 × 14 to 7 × 7 changed regional AUROC by +1.65, macro F1 by +4.72 and accuracy by +4.82. The model got anatomy right and status wrong on 383 images. At a fixed 0.5 binary threshold it had 230 false negatives and 161 false positives.
- **Seed 41.** Moving from 14 × 14 to 7 × 7 changed regional AUROC by -0.57, macro F1 by -2.20 and accuracy by -1.64. The model got anatomy right and status wrong on 416 images. At a fixed 0.5 binary threshold it had 265 false negatives and 162 false positives.
- **Seed 73.** Moving from 14 × 14 to 7 × 7 changed regional AUROC by +1.26, macro F1 by -1.81 and accuracy by +0.99. The model got anatomy right and status wrong on 400 images. At a fixed 0.5 binary threshold it had 314 false negatives and 90 false positives.

## 12B · ConvNeXt-Tiny · Independent regional attention

| Seed | Best / end | Regional AUROC | Joint macro F1 | Joint accuracy | Brier | Minutes |
|---:|---:|---:|---:|---:|---:|---:|
| 17 | 26 / 33 | 87.76% | 79.12% | 79.52% | 0.1765 | 105.4 |
| 41 | 29 / 35 | 87.73% | 77.75% | 78.15% | 0.1847 | 109.5 |
| 73 | 12 / 19 | 87.14% | 77.86% | 77.82% | 0.1856 | 60.1 |

- **Seed 17.** Moving from 14 × 14 to 7 × 7 changed regional AUROC by +1.92, macro F1 by +3.20 and accuracy by +2.03. The AUROC changes relative to final-grid wide sharing and plain classification were +0.85 and +0.35. The model got anatomy right and status wrong on 350 images. At a fixed 0.5 binary threshold it had 260 false negatives and 96 false positives.
- **Seed 41.** Moving from 14 × 14 to 7 × 7 changed regional AUROC by +0.33, macro F1 by +0.23 and accuracy by +0.11. The AUROC changes relative to final-grid wide sharing and plain classification were +1.82 and -0.51. The model got anatomy right and status wrong on 380 images. At a fixed 0.5 binary threshold it had 228 false negatives and 155 false positives.
- **Seed 73.** Moving from 14 × 14 to 7 × 7 changed regional AUROC by +0.36, macro F1 by +2.97 and accuracy by +1.31. The AUROC changes relative to final-grid wide sharing and plain classification were +0.54 and -1.25. The model got anatomy right and status wrong on 382 images. At a fixed 0.5 binary threshold it had 211 false negatives and 175 false positives.

## 12C · EfficientNet-B3 · Wide shared attention

| Seed | Best / end | Regional AUROC | Joint macro F1 | Joint accuracy | Brier | Minutes |
|---:|---:|---:|---:|---:|---:|---:|
| 17 | 8 / 15 | 87.41% | 75.38% | 77.66% | 0.1756 | 22.1 |
| 41 | 6 / 13 | 87.10% | 76.41% | 77.33% | 0.1710 | 17.9 |
| 73 | 4 / 11 | 85.98% | 70.83% | 74.26% | 0.1782 | 15.2 |

- **Seed 17.** Moving from 14 × 14 to 7 × 7 changed regional AUROC by +1.49, macro F1 by +3.78 and accuracy by +2.74. The model got anatomy right and status wrong on 384 images. At a fixed 0.5 binary threshold it had 249 false negatives and 140 false positives.
- **Seed 41.** Moving from 14 × 14 to 7 × 7 changed regional AUROC by +1.48, macro F1 by +4.23 and accuracy by +1.53. The model got anatomy right and status wrong on 397 images. At a fixed 0.5 binary threshold it had 298 false negatives and 101 false positives.
- **Seed 73.** Moving from 14 × 14 to 7 × 7 changed regional AUROC by -0.06, macro F1 by -3.98 and accuracy by -2.74. The model got anatomy right and status wrong on 444 images. At a fixed 0.5 binary threshold it had 371 false negatives and 80 false positives.

## 12D · EfficientNet-B3 · Independent regional attention

| Seed | Best / end | Regional AUROC | Joint macro F1 | Joint accuracy | Brier | Minutes |
|---:|---:|---:|---:|---:|---:|---:|
| 17 | 8 / 15 | 87.04% | 75.59% | 76.62% | 0.1833 | 22.0 |
| 41 | 13 / 20 | 86.69% | 74.02% | 76.73% | 0.1917 | 27.7 |
| 73 | 16 / 23 | 86.90% | 76.78% | 76.83% | 0.1887 | 31.8 |

- **Seed 17.** Moving from 14 × 14 to 7 × 7 changed regional AUROC by -0.28, macro F1 by -1.12 and accuracy by -0.93. The AUROC changes relative to final-grid wide sharing and plain classification were -0.36 and -0.02. The model got anatomy right and status wrong on 403 images. At a fixed 0.5 binary threshold it had 286 false negatives and 120 false positives.
- **Seed 41.** Moving from 14 × 14 to 7 × 7 changed regional AUROC by -0.61, macro F1 by -1.76 and accuracy by -1.10. The AUROC changes relative to final-grid wide sharing and plain classification were -0.40 and -0.46. The model got anatomy right and status wrong on 404 images. At a fixed 0.5 binary threshold it had 293 false negatives and 115 false positives.
- **Seed 73.** Moving from 14 × 14 to 7 × 7 changed regional AUROC by -1.08, macro F1 by -0.70 and accuracy by -1.48. The AUROC changes relative to final-grid wide sharing and plain classification were +0.93 and +0.27. The model got anatomy right and status wrong on 395 images. At a fixed 0.5 binary threshold it had 262 false negatives and 139 false positives.

[Main report](README.md) · [Per-epoch records](epochs.csv) · [All checkpoints compared](runs.csv)
