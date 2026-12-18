# 3. Influence of Demand Characteristics

**Question:** Which types of products benefit from context?

## Contribution by demand category

At each forecast origin, past sales determine the demand category. Regular and intermittent products have an average interval between sales (ADI) below 1.32 and at least 1.32, respectively. Inactive products have observations but no positive sales in the recent window. Undefined products have no observations in that window.

### Share of products / share of the Individual MAE, by category

| Dataset | Regular | Intermittent | Inactive |
|:---|---:|---:|---:|
| Online Retail | 23% / 55% | 62% / 45% | 15% / 0% |
| Dominick's | 45% / 94% | 26% / 6% | 29% / 0% |
| Food Demand | 99% / 100% | — | — |
| Historical | 39% / 97% | 32% / 3% | 30% / 0% |
| UCI | 65% / 92% | 34% / 7% | 1% / 0% |

### Contribution to test gain over Individual (percentage points), mean over backbones

Each contribution is the category's reduction in MAE divided by the total Individual MAE in the same dataset × backbone cell, multiplied by 100. Category contributions sum to the net gain before rounding. Positive values reduce MAE and negative values increase it.

| Dataset · Method | Regular | Intermittent | Inactive | Undefined | Net gain |
|:---|---:|---:|---:|---:|---:|
| Online Retail · Soft-DTW groups | +1.81 | +0.72 | -0.06 | +0.00 | +2.47 |
| Online Retail · Global Context (all products) | -0.86 | -2.61 | -0.20 | +0.00 | -3.67 |
| Online Retail · Activity-Weighted Transfer | +0.76 | +1.20 | -0.03 | +0.00 | +1.94 |
| Dominick's · Soft-DTW groups | +0.11 | +1.74 | -0.05 | +0.00 | +1.79 |
| Dominick's · Global Context (all products) | +0.01 | +1.65 | -0.12 | +0.00 | +1.54 |
| Dominick's · Activity-Weighted Transfer | +0.31 | +1.63 | -0.02 | +0.00 | +1.91 |
| Food Demand · Soft-DTW groups | +0.92 | +0.00 | +0.00 | +0.00 | +0.92 |
| Food Demand · Global Context (all products) | -2.61 | +0.00 | +0.00 | +0.00 | -2.61 |
| Food Demand · Activity-Weighted Transfer | +1.14 | +0.00 | +0.00 | +0.00 | +1.14 |
| Historical · Soft-DTW groups | +2.38 | +0.09 | -0.05 | +0.00 | +2.42 |
| Historical · Global Context (all products) | -2.15 | -0.13 | -0.04 | +0.00 | -2.31 |
| Historical · Activity-Weighted Transfer | +2.24 | +0.16 | -0.01 | +0.00 | +2.39 |
| UCI · Soft-DTW groups | +1.28 | -0.12 | -0.00 | +0.00 | +1.16 |
| UCI · Global Context (all products) | +1.14 | -0.06 | -0.00 | +0.00 | +1.07 |
| UCI · Activity-Weighted Transfer | +1.24 | -0.01 | -0.00 | +0.00 | +1.23 |
| Mean over datasets · Soft-DTW groups | +1.30 | +0.49 | -0.03 | +0.00 | +1.75 |
| Mean over datasets · Global Context (all products) | -0.90 | -0.23 | -0.07 | +0.00 | -1.20 |
| Mean over datasets · Activity-Weighted Transfer | +1.14 | +0.60 | -0.01 | +0.00 | +1.72 |

[Table as CSV](contribution_summary.csv), [per-backbone values](contribution.csv) and [relative gains within categories](../appendix/REPORT.md).

**Reading.** Regular products account for most of the mean gain for Soft-DTW and Activity-Weighted Transfer and for most of the mean loss with Global Context. On Dominick's, intermittent products contribute the most for all three methods.

## Treatment of intermittent and inactive series

Ablation B: the Soft-DTW groups (ten partitions) under five strategies, on the three datasets with sizeable intermittent and inactive shares (Online Retail, Dominick's, Historical) and the four backbones (12 cells). Categories are assigned at each origin from past sales (ADI ≥ 1.32: intermittent; no sales in the window: inactive). Products left out of the groups are forecast alone or grouped among themselves. One strategy was selected on validation from the mean over the 12 cells (`all_grouped`). Gains are computed on fixed product × origin populations, averaged over the 12 cells.

### Gain over Individual (%), mean over 12 cells

| Strategy | All products, validation | All products, test | Intermittent products only, validation | Intermittent products only, test |
|:---|---:|---:|---:|---:|
| **All products grouped** | +0.83 | +2.23 | +3.84 | +7.51 |
| Inactive forecast alone | +0.73 | +2.28 | +4.02 | +8.06 |
| Inactive in their own groups | +0.71 | +2.26 | +4.02 | +8.06 |
| Intermittent and inactive alone | +0.06 | +1.37 | +0.00 | +0.00 |
| Intermittent and inactive in their own groups | +0.33 | +1.61 | +0.70 | +2.47 |

Bold marks the strategy selected on validation. [Per-cell values](strategies.csv).

**Reading.** Intermittent products gain when they share groups with regular ones; leaving them out lowers the mean gain. The treatment of inactive products barely changes the result.
