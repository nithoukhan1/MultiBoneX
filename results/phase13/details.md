# Phase 13 validation details

[Study decision](README.md) · [Seed metrics](runs.csv) · [Pairwise intervals](contrasts.csv) · [Regional results](regions.csv) · [Epoch histories](epochs.csv)

Each row uses the checkpoint selected by mean within-region status AUROC. Sensitivity and specificity use the marginal status probability at 0.5. Macro F1 and accuracy use the winning joint class. Brier is on the probability scale and lower is better.

## 12B · Independent attention

| Seed | Best / total epochs | Regional AUROC | Pooled AUROC | Macro F1 | Accuracy | Brier | Sensitivity | Specificity | Minutes |
|---|---|---|---|---|---|---|---|---|---|
| 17 | 26 / 33 | 87.76% | 87.46% | 79.12% | 79.52% | 0.1765 | 70.95% | 89.69% | 105.4 |
| 41 | 29 / 35 | 87.73% | 86.52% | 77.75% | 78.15% | 0.1847 | 74.53% | 83.35% | 109.5 |
| 73 | 12 / 19 | 87.14% | 85.67% | 77.86% | 77.82% | 0.1856 | 76.42% | 81.20% | 60.1 |

## 13A · Uniform pooling

| Seed | Best / total epochs | Regional AUROC | Pooled AUROC | Macro F1 | Accuracy | Brier | Sensitivity | Specificity | Minutes |
|---|---|---|---|---|---|---|---|---|---|
| 17 | 7 / 14 | 88.10% | 87.10% | 76.83% | 78.04% | 0.1579 | 75.08% | 83.14% | 48.7 |
| 41 | 6 / 13 | 87.47% | 87.13% | 77.93% | 78.97% | 0.1525 | 74.64% | 84.85% | 44.2 |
| 73 | 7 / 14 | 87.71% | 86.35% | 77.30% | 77.05% | 0.1669 | 73.41% | 82.49% | 47.6 |

Matched regional AUROC differences from 12B were +0.343, -0.267 and +0.570 percentage points in seed order.

## 13B · Residual attention

| Seed | Best / total epochs | Regional AUROC | Pooled AUROC | Macro F1 | Accuracy | Brier | Sensitivity | Specificity | Minutes |
|---|---|---|---|---|---|---|---|---|---|
| 17 | 13 / 20 | 87.59% | 85.41% | 76.40% | 76.94% | 0.1951 | 68.38% | 86.90% | 68.6 |
| 41 | 5 / 12 | 86.84% | 85.37% | 75.75% | 76.78% | 0.1661 | 68.83% | 86.68% | 41.0 |
| 73 | 11 / 18 | 87.75% | 86.53% | 78.87% | 77.05% | 0.1881 | 70.06% | 84.96% | 60.9 |

Matched regional AUROC differences from 12B were -0.167, -0.897 and +0.615 percentage points in seed order.

## 13C · Ordinary ranking

| Seed | Best / total epochs | Regional AUROC | Pooled AUROC | Macro F1 | Accuracy | Brier | Sensitivity | Specificity | Minutes |
|---|---|---|---|---|---|---|---|---|---|
| 17 | 13 / 20 | 87.45% | 86.02% | 77.53% | 77.66% | 0.1857 | 71.84% | 85.18% | 64.2 |
| 41 | 5 / 12 | 87.50% | 85.44% | 75.08% | 75.74% | 0.1683 | 68.72% | 84.53% | 38.0 |
| 73 | 8 / 15 | 87.52% | 86.37% | 78.65% | 76.73% | 0.1751 | 72.29% | 82.49% | 47.0 |

Matched regional AUROC differences from 12B were -0.312, -0.233 and +0.386 percentage points in seed order.

## 13D · Uniform reference

| Seed | Best / total epochs | Regional AUROC | Pooled AUROC | Macro F1 | Accuracy | Brier | Sensitivity | Specificity | Minutes |
|---|---|---|---|---|---|---|---|---|---|
| 17 | 10 / 17 | 87.30% | 85.35% | 76.41% | 77.60% | 0.1854 | 72.29% | 84.64% | 55.3 |
| 41 | 15 / 22 | 87.86% | 87.44% | 78.83% | 79.35% | 0.1689 | 73.97% | 86.57% | 69.7 |
| 73 | 11 / 18 | 87.19% | 86.39% | 76.68% | 77.49% | 0.1808 | 70.39% | 86.47% | 56.6 |

Matched regional AUROC differences from 12B were -0.463, +0.130 and +0.058 percentage points in seed order.

## 13E · Dual reference

| Seed | Best / total epochs | Regional AUROC | Pooled AUROC | Macro F1 | Accuracy | Brier | Sensitivity | Specificity | Minutes |
|---|---|---|---|---|---|---|---|---|---|
| 17 | 10 / 17 | 87.33% | 85.72% | 75.09% | 77.22% | 0.1755 | 70.61% | 85.82% | 55.4 |
| 41 | 5 / 12 | 87.34% | 85.46% | 74.54% | 76.34% | 0.1676 | 71.40% | 83.78% | 38.0 |
| 73 | 7 / 14 | 87.19% | 85.79% | 75.22% | 75.74% | 0.1832 | 79.22% | 74.54% | 44.1 |

Matched regional AUROC differences from 12B were -0.433, -0.397 and +0.055 percentage points in seed order.

## Regional status AUROC

Each column averages the three seed scores. The support counts refer to images. The last column is in percentage points.

| Region | Images | Positive | 12B | 13A | 13B | 13C | 13D | 13E | 13E minus 12B |
|---|---|---|---|---|---|---|---|---|---|
| Elbow | 315 | 164 | 81.29% | 81.34% | 80.44% | 81.90% | 80.80% | 81.12% | -0.17 |
| Finger | 287 | 160 | 84.13% | 84.98% | 84.20% | 84.97% | 85.25% | 85.88% | +1.75 |
| Forearm | 192 | 74 | 78.42% | 78.99% | 78.17% | 76.76% | 78.65% | 77.89% | -0.53 |
| Hand | 264 | 162 | 94.25% | 95.03% | 94.38% | 95.32% | 94.36% | 95.22% | +0.98 |
| Humerus | 137 | 74 | 95.21% | 94.97% | 94.98% | 94.97% | 95.38% | 94.72% | -0.49 |
| LegANKLE | 37 | 18 | 82.46% | 84.21% | 81.09% | 79.04% | 81.38% | 79.73% | -2.73 |
| LegFOOT | 27 | 16 | 88.83% | 87.12% | 88.83% | 88.45% | 86.55% | 87.50% | -1.33 |
| LegHIP | 46 | 17 | 98.58% | 98.51% | 98.78% | 98.51% | 98.85% | 97.97% | -0.61 |
| LegKNEE | 45 | 20 | 96.60% | 96.73% | 97.80% | 98.13% | 97.47% | 97.00% | +0.40 |
| Shoulder | 227 | 98 | 88.45% | 89.37% | 88.39% | 89.44% | 88.65% | 88.76% | +0.31 |
| Wrist | 249 | 92 | 74.76% | 74.10% | 74.27% | 74.88% | 74.62% | 74.34% | -0.42 |

## Does the correction change predictions at inference?

The same model and input are evaluated with and without the correction. All changes below are on minus off. A fixed error is a previously incorrect joint prediction that becomes correct. A new error is the reverse. Counts are means per fit over 1,826 images. The model was trained with the correction in both cases.

| Model | Regional AUROC change, points | Macro F1 change, points | Accuracy change, points | Mean absolute change in status probability | Joint class changes | Fixed errors | New errors |
|---|---|---|---|---|---|---|---|
| 13B | +0.010 | -0.030 | +0.073 | 0.0047 | 8.0 | 4.7 | 3.3 |
| 13C | -0.002 | +0.053 | +0.000 | 0.0033 | 4.0 | 2.0 | 2.0 |
| 13D | +0.002 | -0.313 | -0.110 | 0.0033 | 7.3 | 2.7 | 4.7 |
| 13E | +0.043 | -0.120 | +0.146 | 0.0071 | 14.3 | 8.3 | 5.7 |
