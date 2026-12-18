# 5. Computational Efficiency

**Question:** Do the gains justify the additional computation?

## Number of partitions

Each partition is one k-medoids run of the Soft-DTW clustering (a different seed) or one random permutation of its labels; the forecasts of the first 1, 3, 5 or 10 partitions are averaged. Gain (%) = 100·(1 − MAE / MAE_Individual), test split, averaged over the five datasets (a mean of percentages, not a pooled MAE).

### Gain over Individual (%) by number of averaged partitions, mean over datasets

| Backbone, groups | 1 partition | 3 partitions | 5 partitions | 10 partitions |
|:---|---:|---:|---:|---:|
| Chronos-2, Soft-DTW groups | +0.98 | +1.08 | +1.06 | +1.09 |
| Chronos-2, Random groups | +0.61 | +0.72 | +0.76 | +0.76 |
| TimesFM 3, Soft-DTW groups | +2.00 | +2.17 | +2.17 | +2.21 |
| TimesFM 3, Random groups | +2.58 | +2.74 | +2.75 | +2.71 |
| Toto 2.0, Soft-DTW groups | +3.41 | +3.66 | +3.77 | +3.86 |
| Toto 2.0, Random groups | +3.56 | +3.85 | +3.89 | +3.90 |
| Moirai 1.1, Soft-DTW groups | -0.67 | -0.33 | -0.15 | -0.15 |
| Moirai 1.1, Random groups | -5.14 | -4.07 | -3.75 | -3.50 |

[Incremental gain figure](../appendix/partitions_gain.pdf) and [per-cell values](partitions.csv).

**Reading.** One partition already gives most of the gain and three to five give nearly all of it; only random groups with Moirai 1.1 keep improving up to ten.

## Accuracy–cost trade-off

Wall-clock time of the model calls per forecast origin, averaged over the validation and test origins and measured with CUDA synchronisation on one 32 GB GPU; each forecast was computed once and cached. Groups use the selected K and ten partitions, i.e. ten model calls per origin. Soft-DTW groups also include the CPU time to form them (the Soft-DTW distance matrix, computed once per origin and shared by the four backbones, and k-medoids). Random groups need no clustering in practice and are timed by their model calls only. Global Transfer needs both the Individual and the group forecasts; fitting its weight takes seconds. Moirai's time includes the CPU sampling of its predictive mixture. Activity-Weighted Transfer uses the same forecasts as Global Transfer, so its inference cost is the same. The activity-level and diverse groups of experiment E were not timed separately; their model calls match those of random groups of the same sizes.

| Inference time per origin (s), mean over datasets | Chronos-2 | TimesFM 3 | Toto 2.0 | Moirai 1.1 |
|:---|---:|---:|---:|---:|
| Individual | 0.46 | 3.54 | 3.33 | 3.04 |
| Soft-DTW groups (10 partitions) | 13.07 | 33.47 | 31.63 | 45.43 |
| Random groups (10 partitions) | 5.96 | 27.84 | 26.02 | 40.45 |
| Global Transfer (Individual + Soft-DTW groups) | 13.53 | 37.00 | 34.96 | 48.46 |
| Activity-Weighted Transfer (Individual + Soft-DTW groups) | 13.53 | 37.00 | 34.96 | 48.46 |
| Global Context (all products) | 0.49 | 0.80 | 0.49 | 11.05 |

| Relative to Individual (geometric mean over datasets) | Chronos-2 | TimesFM 3 | Toto 2.0 | Moirai 1.1 |
|:---|---:|---:|---:|---:|
| Individual | 1.0× | 1.0× | 1.0× | 1.0× |
| Soft-DTW groups (10 partitions) | 23.9× | 6.8× | 5.7× | 12.8× |
| Random groups (10 partitions) | 11.6× | 5.4× | 4.1× | 11.6× |
| Global Transfer (Individual + Soft-DTW groups) | 25.2× | 8.1× | 7.2× | 13.9× |
| Activity-Weighted Transfer (Individual + Soft-DTW groups) | 25.2× | 8.1× | 7.2× | 13.9× |
| Global Context (all products) | 0.8× | 0.2× | 0.1× | 1.8× |

| Peak GPU memory (GB), largest dataset | Chronos-2 | TimesFM 3 | Toto 2.0 | Moirai 1.1 |
|:---|---:|---:|---:|---:|
| Individual | 0.51 | 1.25 | 1.30 | 0.36 |
| Groups (one model call) | 1.01 | 1.51 | 1.96 | 1.44 |
| Global Context | 1.73 | 2.66 | 2.89 | 2.87 |

[Accuracy–cost figure](cost_tradeoff.pdf). Both panels use the same test-gain scale. Their log wall-time ranges differ. Wall times are geometric mean ratios over datasets. The black plus marks Individual at 1× and 0% gain. [Per-cell timings](cost.csv).

**Reading.** With ten partitions, groups take from about 4 to 25 times the time of Individual. Global Context is cheaper than Individual on three backbones, but it is the least accurate option for TimesFM 3 and Moirai 1.1.
