# Appendix

## A1. Effectiveness of Cross-Series Context

### Summary of the main methods

Gain over Individual (%): median over the four backbones [min; max], cells above zero and worst cell over the 20 dataset × backbone cells.

| Method | Online Retail | Dominick's | Food Demand | Historical | UCI | Cells > 0 | Worst cell |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Moving median | +0.99 [-0.32; +6.44] | +0.05 [-0.38; +3.91] | -1.50 [-2.80; -0.73] | -11.18 [-13.67; -9.43] | -1.73 [-2.43; -1.27] | 4/20 | -13.67 (TimesFM 3, Historical) |
| Global Context (all products) | -1.24 [-13.65; +1.47] | +0.20 [-1.24; +7.00] | -0.13 [-11.75; +1.56] | +0.79 [-16.49; +5.66] | +1.10 [+0.09; +2.00] | 13/20 | -16.49 (Moirai 1.1, Historical) |
| Random groups | +1.22 [-9.85; +9.00] | +0.81 [-0.87; +7.04] | +1.08 [-0.77; +2.03] | +1.55 [-8.10; +6.33] | +1.21 [+0.79; +2.01] | 14/20 | -9.85 (Moirai 1.1, Online Retail) |
| Soft-DTW groups | +2.17 [-2.75; +8.28] | +0.28 [+0.11; +6.51] | +1.09 [-0.61; +2.10] | +2.05 [-0.38; +5.96] | +1.02 [+0.79; +1.80] | 17/20 | -2.75 (Moirai 1.1, Online Retail) |
| Global Transfer (one weight) | +2.21 [-0.06; +8.28] | +0.38 [+0.00; +5.93] | +1.18 [+0.16; +2.10] | +2.35 [+0.34; +4.23] | +0.88 [+0.77; +1.80] | 18/20 | -0.06 (Moirai 1.1, Online Retail) |
| Activity-Weighted Transfer | +2.06 [+0.04; +3.60] | +0.60 [+0.00; +6.46] | +1.20 [+0.22; +1.94] | +2.41 [+0.64; +4.10] | +1.13 [+0.86; +1.80] | 20/20 | +0.00 (Moirai 1.1, Dominick's) |

#### Variance of the gain of the four bounded groupings (random, Soft-DTW, activity level, diverse) over the 20 cells (80 values, balanced design, descriptive)

| Factor | Share of total sum of squares (%) |
|:---|---:|
| Dataset | 0.9 |
| Backbone | 37.5 |
| Dataset × backbone | 51.4 |
| Grouping criterion | 0.8 |
| Criterion × backbone | 3.5 |
| Residual (other criterion interactions) | 5.9 |

#### Moving median: gain over Individual (%)

| Dataset | Chronos-2 | TimesFM 3 | Toto 2.0 | Moirai 1.1 |
|:---|---:|---:|---:|---:|
| Online Retail | -0.32 | +6.44 | -0.01 | +1.99 |
| Dominick's | -0.33 | -0.38 | +3.91 | +0.44 |
| Food Demand | -0.73 | -1.64 | -2.80 | -1.36 |
| Historical | -12.05 | -13.67 | -10.32 | -9.43 |
| UCI | -1.40 | -2.06 | -2.43 | -1.27 |
| Mean over datasets | -2.97 | -2.26 | -2.33 | -1.93 |

#### Seasonal naive: gain over Individual (%)

| Dataset | Chronos-2 | TimesFM 3 | Toto 2.0 | Moirai 1.1 |
|:---|---:|---:|---:|---:|
| Online Retail | -79.93 | -67.81 | -79.38 | -75.80 |
| Dominick's | -118.75 | -118.86 | -109.50 | -117.08 |
| Food Demand | -56.69 | -58.09 | -59.91 | -57.65 |
| Historical | -61.39 | -63.72 | -58.91 | -57.61 |
| UCI | -29.22 | -30.07 | -30.54 | -29.06 |
| Mean over datasets | -69.19 | -67.71 | -67.65 | -67.44 |

Test MAE of every method at each origin: `per_origin.csv`.

## A2. Impact of Context Size and Composition

### Context size: mean over datasets

#### Validation gain over Individual (%) by number of groups K

| K | Chronos-2 | TimesFM 3 | Toto 2.0 | Moirai 1.1 |
|:---|---:|---:|---:|---:|
| 1 (all products) | +0.22 | -3.64 | +4.61 | -6.71 |
| 4 | +0.20 | -0.02 | +4.37 | -1.96 |
| 8 | +0.30 | -0.01 | +4.25 | -0.96 |
| 16 | +0.23 | +0.40 | +4.27 | -0.85 |
| 32 | +0.23 | +1.07 | +4.25 | -0.40 |
| 64 | +0.22 | +1.40 | +4.20 | -0.16 |
| 128 | +0.33 | +1.11 | +4.02 | +0.08 |

### Partition stability

[Stability and accuracy](stability.pdf). Each point is a dataset × backbone cell. The two labels identify the largest Soft-DTW gains over random groups for Moirai 1.1.

## A3. Influence of Demand Characteristics

### Relative gain within each demand category

Relative gain within each ADI category (%, median over backbones). Inactive products have a near-zero Individual MAE, so their relative changes are large but negligible in absolute terms.

#### Regular products

| Method | Online Retail | Dominick's | Food Demand | Historical | UCI |
|:---|---:|---:|---:|---:|---:|
| Soft-DTW groups | +0.40 | +0.06 | +1.09 | +2.28 | +1.25 |
| Global Context (all products) | -0.87 | +0.16 | -0.13 | +1.43 | +1.27 |
| Activity-Weighted Transfer | +0.52 | +0.37 | +1.20 | +2.04 | +1.26 |

#### Intermittent products

| Method | Online Retail | Dominick's | Historical | UCI |
|:---|---:|---:|---:|---:|
| Soft-DTW groups | +1.79 | +5.24 | +1.39 | -0.60 |
| Global Context (all products) | -3.10 | +4.48 | -13.96 | -0.75 |
| Activity-Weighted Transfer | +1.64 | +4.61 | +8.17 | -0.04 |

#### Inactive products

| Method | Online Retail | Dominick's | Historical | UCI |
|:---|---:|---:|---:|---:|
| Soft-DTW groups | -29.01 | -177.97 | -42.14 | -0.13 |
| Global Context (all products) | -99.12 | -196.50 | -48.01 | -0.04 |
| Activity-Weighted Transfer | -19.21 | -27.00 | -5.53 | -0.01 |

## A4. Combining Individual and Contextual Forecasts

### Weights, validation and remaining controls

#### Global Transfer: Soft-DTW − random groups (points)

| Dataset | Chronos-2 | TimesFM 3 | Toto 2.0 | Moirai 1.1 |
|:---|---:|---:|---:|---:|
| Online Retail | +0.68 | -0.73 | +1.04 | -0.06 |
| Dominick's | +0.04 | -1.07 | -0.66 | -0.23 |
| Food Demand | +0.07 | +0.07 | -0.10 | +0.30 |
| Historical | +0.55 | +0.13 | -0.52 | +1.34 |
| UCI | -0.05 | -0.51 | -0.22 | +0.16 |
| Mean over datasets | +0.26 | -0.42 | -0.09 | +0.30 |

#### Activity-Weighted − Global Transfer (points)

| Dataset | Chronos-2 | TimesFM 3 | Toto 2.0 | Moirai 1.1 |
|:---|---:|---:|---:|---:|
| Online Retail | +0.12 | -5.09 | -0.02 | +0.09 |
| Dominick's | +0.00 | +0.43 | +0.53 | +0.00 |
| Food Demand | +0.06 | -0.16 | +0.01 | +0.02 |
| Historical | +0.19 | +0.31 | -0.65 | +0.45 |
| UCI | +0.09 | +0.44 | -0.00 | +0.05 |
| Mean over datasets | +0.09 | -0.81 | -0.03 | +0.12 |

#### Validation and test gain (%, median over backbones)

| Dataset, method | Validation | Test |
|:---|---:|---:|
| Online Retail, Soft-DTW groups | +5.31 | +2.17 |
| Online Retail, Global Transfer, random groups | +5.86 | +1.35 |
| Online Retail, Global Transfer (one weight) | +5.64 | +2.21 |
| Online Retail, Activity-Weighted Transfer | +6.52 | +2.06 |
| Dominick's, Soft-DTW groups | -0.84 | +0.28 |
| Dominick's, Global Transfer, random groups | +0.68 | +0.89 |
| Dominick's, Global Transfer (one weight) | +0.23 | +0.38 |
| Dominick's, Activity-Weighted Transfer | +0.65 | +0.60 |
| Food Demand, Soft-DTW groups | +1.35 | +1.09 |
| Food Demand, Global Transfer, random groups | +1.98 | +1.08 |
| Food Demand, Global Transfer (one weight) | +1.37 | +1.18 |
| Food Demand, Activity-Weighted Transfer | +1.42 | +1.20 |
| Historical, Soft-DTW groups | +0.47 | +2.05 |
| Historical, Global Transfer, random groups | +1.31 | +1.78 |
| Historical, Global Transfer (one weight) | +1.57 | +2.35 |
| Historical, Activity-Weighted Transfer | +1.94 | +2.41 |
| UCI, Soft-DTW groups | +2.58 | +1.02 |
| UCI, Global Transfer, random groups | +4.16 | +1.07 |
| UCI, Global Transfer (one weight) | +2.60 | +0.88 |
| UCI, Activity-Weighted Transfer | +2.96 | +1.13 |

#### Weights (0 = Individual, 1 = groups)

Global Transfer weight fitted on validation, and median Activity-Weighted weight per ADI category on the test origins (recovered exactly from the stored forecasts).

| Cell | Global Transfer | Activity-Weighted, regular | Activity-Weighted, intermittent | Activity-Weighted, inactive |
|:---|---:|---:|---:|---:|
| Online Retail, Chronos-2 | 0.56 | 0.97 | 0.11 | 0.02 |
| Online Retail, TimesFM 3 | 1.00 | 0.04 | 0.94 | 0.99 |
| Online Retail, Toto 2.0 | 0.90 | 0.93 | 0.90 | 0.89 |
| Online Retail, Moirai 1.1 | 0.42 | 0.45 | 0.36 | 0.36 |
| Dominick's, Chronos-2 | 0.57 | 0.58 | 0.54 | 0.54 |
| Dominick's, TimesFM 3 | 0.11 | 0.28 | 0.99 | 0.96 |
| Dominick's, Toto 2.0 | 0.86 | 0.85 | 0.41 | 0.37 |
| Dominick's, Moirai 1.1 | 0.00 | 0.00 | 0.00 | 0.00 |
| Food Demand, Chronos-2 | 0.60 | 0.58 | — | — |
| Food Demand, TimesFM 3 | 1.00 | 1.00 | — | — |
| Food Demand, Toto 2.0 | 0.90 | 0.79 | — | — |
| Food Demand, Moirai 1.1 | 0.89 | 0.83 | — | — |
| Historical, Chronos-2 | 1.00 | 0.81 | 0.85 | 0.91 |
| Historical, TimesFM 3 | 0.30 | 0.34 | 0.13 | 0.10 |
| Historical, Toto 2.0 | 0.59 | 0.67 | 0.78 | 0.81 |
| Historical, Moirai 1.1 | 0.57 | 0.38 | 0.74 | 0.79 |
| UCI, Chronos-2 | 0.36 | 0.01 | 0.00 | 0.00 |
| UCI, TimesFM 3 | 0.86 | 0.92 | 0.01 | 0.01 |
| UCI, Toto 2.0 | 1.00 | 1.00 | 1.00 | 1.00 |
| UCI, Moirai 1.1 | 1.00 | 0.98 | 0.99 | 0.98 |

#### Remaining controls: gain over Individual (%, median over backbones)

Single partitions (`softdtw`, `random_context`, `*_context`) and the remaining transfers of the random, activity-level and diverse groups.

| Method key (docs/NAMING.md) | Online Retail | Dominick's | Food Demand | Historical | UCI |
|:---|---:|---:|---:|---:|---:|
| diverse_activity_transfer | +1.52 | +0.76 | +1.15 | +2.25 | +1.11 |
| diverse_context | +0.95 | +0.75 | +1.05 | +1.40 | +1.01 |
| diverse_global_transfer | +1.27 | +0.91 | +1.07 | +1.89 | +1.10 |
| level_activity_transfer | +2.05 | +0.71 | +1.18 | +2.33 | +1.31 |
| level_context | +1.66 | +0.32 | +1.01 | +1.11 | +0.75 |
| level_global_transfer | +1.53 | +0.40 | +1.09 | +1.71 | +0.86 |
| random_activity_transfer | +1.57 | +0.78 | +1.15 | +2.33 | +1.09 |
| random_context | +1.01 | +0.74 | +1.05 | +1.25 | +0.99 |
| random_equal_transfer | +1.26 | +0.74 | +1.03 | +1.42 | +0.98 |
| softdtw | +1.87 | +0.18 | +0.82 | +1.41 | +0.79 |

### Gate ablation: average ranks

Methods are ranked by test MAE within each of the 20 dataset × backbone cells (rank 1 is lowest MAE). Friedman χ² = 47.5, p = 4.4e-08. The Nemenyi critical difference at 0.05 is 2.35. These statistics are exploratory. [Source ranks](gate_ranks.csv).

| Method | Average rank |
|:---|---:|
| Activity-Weighted Transfer | 3.00 |
| Fixed-decay gate | 3.15 |
| One weight (Global Transfer) | 4.08 |
| One weight, random groups | 4.15 |
| Volume-only gate | 4.25 |
| Soft-DTW groups alone | 4.85 |
| Equal Transfer (w = 0.5) | 4.95 |
| Individual | 7.58 |

Each row below lists a maximal set with a rank span below the Nemenyi critical difference.

- Activity-Weighted Transfer · Fixed-decay gate · One weight (Global Transfer) · One weight, random groups · Volume-only gate · Soft-DTW groups alone · Equal Transfer (w = 0.5)

## A5. Computational Efficiency

### Number of partitions

[Partition gains](partitions_gain.pdf). Bars show successive changes in mean test gain as the ensemble grows from 1 to 3, 3 to 5, and 5 to 10 partitions.

### Accuracy by method

Mean test gain over Individual (%), averaged over datasets.

| Method | Chronos-2 | TimesFM 3 | Toto 2.0 | Moirai 1.1 |
|:---|---:|---:|---:|---:|
| Individual | +0.00 | +0.00 | +0.00 | +0.00 |
| Soft-DTW groups (10 partitions) | +1.09 | +2.21 | +3.86 | -0.15 |
| Random groups (10 partitions) | +0.76 | +2.71 | +3.90 | -3.50 |
| Global Transfer (Individual + Soft-DTW groups) | +1.22 | +2.37 | +3.42 | +0.50 |
| Activity-Weighted Transfer (Individual + Soft-DTW groups) | +1.31 | +1.55 | +3.40 | +0.62 |
| Global Context (all products) | +0.89 | -3.16 | +3.54 | -6.05 |

[Runtime and memory tables](../5_efficiency/REPORT.md).

## A6. Exploratory statistics

### Exploratory tests on the mean MAE of each cell

Ranks and tests are descriptive support only: the conclusions of the five sections do not rest on these p-values.

#### Average ranks and critical difference

The main methods are ranked by test MAE within each of the 20 dataset × backbone cells (rank 1 = lowest MAE; ties share the average rank). Friedman χ² = 48.6, p = 7.6e-08. Nemenyi critical difference at 0.05 is 2.69. Seasonal naive placed last in every cell and was excluded from ranking. Ranks depend on the set of methods compared. [Source ranks](ranks.csv).

| Method | Average rank |
|:---|---:|
| Activity-Weighted Transfer | 3.25 |
| Global Transfer | 3.62 |
| Soft-DTW groups | 4.05 |
| Diverse groups | 4.45 |
| Activity-level groups | 4.55 |
| Random groups | 4.55 |
| Global Context | 6.00 |
| Individual | 6.82 |
| Moving median | 7.70 |

Each row below lists a maximal set with a rank span below the Nemenyi critical difference.

- Activity-Weighted Transfer · Global Transfer · Soft-DTW groups · Diverse groups · Activity-level groups · Random groups
- Global Transfer · Soft-DTW groups · Diverse groups · Activity-level groups · Random groups · Global Context
- Diverse groups · Activity-level groups · Random groups · Global Context · Individual
- Global Context · Individual · Moving median

#### Pairwise contrasts: Wilcoxon signed-rank tests

Each test compares two methods over the dataset × backbone cells (20, or 12 for the strategies), using the mean MAE of each cell on the test split. Because MAE scales differ by a factor of 40 between datasets, the paired two-sided Wilcoxon signed-rank test is applied to log(MAE_A / MAE_B), which is scale-free; cells with identical MAE are dropped from the ranking. Gain of A over B = 100·(1 − MAE_A / MAE_B). p-values are Holm-adjusted within each family (* : below 0.05). Caveats: the four backbones of a dataset share its data, so the cells are not fully independent; with five datasets per backbone no per-backbone test can reach 0.05; the test periods had been inspected in earlier protocol versions, so the tests are exploratory.

| Contrast (A vs B) | Cells | Median gain of A over B (%) | Mean gain of A over B (%) | Cells where A wins | W | p | p (Holm) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Composition: Random groups vs Individual | 20 | +1.21 | +0.97 | 14/20 | 53 | 0.053 | 0.213 |
| Composition: Soft-DTW vs random groups | 20 | +0.09 | +0.71 | 11/20 | 86 | 0.498 | 1.000 |
| Composition: Activity-level vs random groups | 20 | +0.08 | +0.36 | 12/20 | 92 | 0.648 | 1.000 |
| Composition: Diverse vs random groups | 20 | +0.00 | +0.04 | 10/20 | 98 | 0.812 | 1.000 |
| Size: Global Context vs random groups | 20 | -0.26 | -2.19 | 6/20 | 32 | 0.005 | 0.005 * |
| Combination: Global Transfer vs Soft-DTW groups alone | 20 | +0.02 | +0.11 | 12/20 | 45 | 0.252 | 0.252 |
| Combination: Global Transfer vs Individual | 20 | +0.82 | +1.88 | 18/20 | 1 | 0.000 | 0.000 * |
| Strategies (vs all grouped, 12 cells): Inactive forecast alone | 12 | +0.07 | +0.06 | 7/12 | 26 | 0.339 | 0.679 |
| Strategies (vs all grouped, 12 cells): Inactive in their own groups | 12 | +0.02 | +0.03 | 7/12 | 30 | 0.519 | 0.679 |
| Strategies (vs all grouped, 12 cells): Intermittent and inactive alone | 12 | -0.42 | -0.92 | 2/12 | 17 | 0.092 | 0.369 |
| Strategies (vs all grouped, 12 cells): Intermittent and inactive in their own groups | 12 | -0.45 | -0.62 | 3/12 | 17 | 0.092 | 0.369 |
| Partitions (Soft-DTW groups): 10 vs 1 partition | 20 | +0.20 | +0.33 | 18/20 | 20 | 0.001 | 0.001 * |
| Partitions (Soft-DTW groups): 10 vs 5 partitions | 20 | +0.04 | +0.04 | 17/20 | 38 | 0.011 | 0.011 * |
| Gate (vs one weight): Equal Transfer (w = 0.5) | 20 | -0.10 | -0.43 | 6/20 | 54 | 0.058 | 0.233 |
| Gate (vs one weight): Fixed-decay gate | 20 | +0.04 | +0.01 | 13/20 | 59 | 0.090 | 0.233 |
| Gate (vs one weight): Volume-only gate | 20 | +0.00 | -0.29 | 10/20 | 90 | 0.596 | 0.596 |
| Gate (vs one weight): Activity-Weighted Transfer | 20 | +0.06 | -0.18 | 15/20 | 57 | 0.076 | 0.233 |

[Pairwise test results](wilcoxon.csv).

### Precision of three contrasts within each cell

For each origin, the cross-sectional sum of each product's absolute errors (weighted as in the reported MAE) absorbs the shocks common to all products; summing over origins gives the reported MAE exactly. Origins are resampled in moving blocks of two consecutive origins (4000 draws, seed 0), since neighbouring origins share two of their four targets, and the contrast is recomputed as a ratio of sums. Intervals are 95% percentile intervals without multiplicity adjustment. The test periods had been inspected in earlier protocol versions, so the intervals describe the precision of the estimates, not a confirmation. With five monthly or short-history origins the intervals are wide.

#### Summary

| Contrast (20 cells) | Interval above 0 | Interval includes 0 | Interval below 0 |
|:---|---:|---:|---:|
| Random groups vs Individual | 11 | 7 | 2 |
| Soft-DTW vs random groups | 5 | 11 | 4 |
| Global Transfer vs Individual | 15 | 5 | 0 |

#### Random groups vs Individual (points of the Individual MAE)

| Dataset | Chronos-2 | TimesFM 3 | Toto 2.0 | Moirai 1.1 |
|:---|---:|---:|---:|---:|
| Online Retail | -0.02 [-0.61; +0.42] | +9.00 [+5.02; +13.91] | +2.46 [-0.85; +6.01] | -9.85 [-11.15; -7.88] |
| Dominick's | +0.16 [-0.71; +0.93] | +1.45 [+0.56; +2.54] | +7.04 [+1.26; +13.15] | -0.87 [-2.03; +0.65] |
| Food Demand | -0.77 [-3.78; +1.49] | +2.03 [+1.23; +2.88] | +1.64 [+1.23; +2.10] | +0.52 [-0.15; +1.13] |
| Historical | +3.36 [+1.56; +7.66] | -0.25 [-1.70; +2.42] | +6.33 [+3.28; +8.47] | -8.10 [-14.56; -2.90] |
| UCI | +1.09 [+0.74; +1.89] | +1.33 [+0.95; +1.48] | +2.01 [+0.90; +3.35] | +0.79 [+0.19; +1.95] |

#### Soft-DTW vs random groups (points of the Individual MAE)

| Dataset | Chronos-2 | TimesFM 3 | Toto 2.0 | Moirai 1.1 |
|:---|---:|---:|---:|---:|
| Online Retail | +0.80 [+0.31; +1.21] | -0.72 [-1.56; +0.27] | +1.11 [+0.39; +1.69] | +7.09 [+5.87; +8.74] |
| Dominick's | +0.11 [-0.22; +0.52] | -1.18 [-2.00; -0.81] | -0.53 [-0.90; -0.09] | +0.99 [-0.06; +1.77] |
| Food Demand | +0.16 [-0.19; +0.52] | +0.07 [-0.32; +0.53] | -0.19 [-0.41; +0.02] | +0.22 [-0.00; +0.39] |
| Historical | +0.55 [+0.23; +0.83] | -0.13 [-2.40; +1.57] | -0.37 [-1.11; +0.23] | +8.29 [+6.38; +10.28] |
| UCI | -0.01 [-0.18; +0.08] | -0.53 [-0.78; -0.45] | -0.22 [-0.45; -0.07] | +0.16 [-0.20; +0.45] |

#### Global Transfer vs Individual (points of the Individual MAE)

| Dataset | Chronos-2 | TimesFM 3 | Toto 2.0 | Moirai 1.1 |
|:---|---:|---:|---:|---:|
| Online Retail | +0.80 [+0.26; +1.23] | +8.28 [+4.65; +13.06] | +3.62 [+0.98; +6.39] | -0.06 [-0.90; +1.05] |
| Dominick's | +0.46 [+0.11; +0.88] | +0.30 [+0.18; +0.40] | +5.93 [+0.84; +11.04] | +0.00 [+0.00; +0.00] |
| Food Demand | +0.16 [-1.69; +1.65] | +2.10 [+1.32; +2.90] | +1.54 [+1.09; +2.05] | +0.82 [+0.11; +1.39] |
| Historical | +3.91 [+1.97; +8.02] | +0.34 [-0.62; +1.44] | +4.23 [+2.33; +6.02] | +0.79 [-1.75; +2.67] |
| UCI | +0.77 [+0.65; +0.98] | +0.82 [+0.30; +0.97] | +1.80 [+0.76; +2.98] | +0.95 [+0.58; +2.03] |

Per-cell values: `intervals.csv`.
