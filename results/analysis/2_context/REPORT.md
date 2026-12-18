# 2. Impact of Context Size and Composition

**Question:** Does it matter which series are grouped, or how many?

## Context composition

Four ways of forming groups of exactly the same sizes (same origin, seed and K; ten partitions averaged): random, Soft-DTW (similar shape), activity level (similar recent volume) and diverse (each group mixes all Soft-DTW clusters). Random groups measure the effect of context alone; the other groupings, compared with random groups, measure the effect of choosing the neighbours. Gain (%) = 100·(1 − MAE / MAE_Individual), test split, computed per dataset and averaged over the five datasets (a mean of percentages, not a pooled MAE).

### Gain over Individual (%): mean over the five datasets (datasets with a gain)

| Grouping | Chronos-2 | TimesFM 3 | Toto 2.0 | Moirai 1.1 |
|:---|---:|---:|---:|---:|
| Random groups | +0.76 (3/5) | +2.71 (4/5) | +3.90 (5/5) | -3.50 (2/5) |
| Soft-DTW groups | +1.09 (4/5) | +2.21 (4/5) | +3.86 (5/5) | -0.15 (4/5) |
| Activity-level groups | +0.90 (4/5) | +2.30 (4/5) | +3.48 (5/5) | -1.17 (2/5) |
| Diverse groups | +0.79 (3/5) | +2.77 (5/5) | +3.89 (5/5) | -3.43 (2/5) |

### Difference with random groups (points): mean over the five datasets (datasets where the grouping wins)

| Grouping − random groups | Chronos-2 | TimesFM 3 | Toto 2.0 | Moirai 1.1 |
|:---|---:|---:|---:|---:|
| Soft-DTW groups | +0.32 (4/5) | -0.50 (1/5) | -0.04 (1/5) | +3.35 (5/5) |
| Activity-level groups | +0.14 (4/5) | -0.42 (2/5) | -0.42 (3/5) | +2.34 (3/5) |
| Diverse groups | +0.03 (3/5) | +0.06 (4/5) | -0.01 (1/5) | +0.08 (2/5) |

[Per-dataset gains](grouping.csv).

**Reading.** Opposite criteria give very similar accuracy. Only for Moirai 1.1 does similarity help on all five datasets, and there it reduces a loss instead of creating a gain.

## Context size

Bounded contexts use Soft-DTW groups with ten partitions averaged. K = 1 puts every eligible product into one context (Global Context). The search over bounded K used validation origins with inactive products forecast alone.

[Test context-size figure](group_size.pdf). (a) Mean test gain over the five datasets by K. (b) For each dataset and backbone, test gain with Global Context minus test gain at the validation-selected K, in percentage points. All eligible products participate at every K under `all_grouped`. The sweep is exploratory. [Test candidate scores](gain_by_k_test.csv).

[Validation context-size figure](group_size_validation.pdf). (a) Mean validation gain over the five datasets by K. (b) For each dataset and backbone, validation gain with Global Context minus validation gain at the selected K, in percentage points. [All candidate scores and group sizes](gain_by_k.csv).

### Test: bounded random groups and one context with all products (gain %, mean over datasets)

| Test (K selected on validation) | Chronos-2 | TimesFM 3 | Toto 2.0 | Moirai 1.1 |
|:---|---:|---:|---:|---:|
| Random groups | +0.76 | +2.71 | +3.90 | -3.50 |
| Global Context (all products) | +0.89 | -3.16 | +3.54 | -6.05 |

**Reading of the validation sweep.** On average Chronos-2 and Toto 2.0 are little affected by the size, while TimesFM 3 and Moirai 1.1 degrade in large contexts. The average hides opposite cases: on UCI both improve as the groups grow, and so does TimesFM 3 on Dominick's.

## Partition stability

Adjusted Rand Index (ARI) between the Soft-DTW partitions of two seeds at the same origin, and between the partitions of consecutive test origins (same seed); 1 = identical groups, 0 = agreement expected by chance (random groups ≈ 0). ARI depends on the backbone only through K. The advantage is the gain of the Soft-DTW groups minus that of random groups of the same sizes.

### Stability (ARI, mean over backbones) and advantage over random groups

| Dataset | Between seeds (same origin) | Between consecutive origins | Soft-DTW − random groups (points, mean) |
|:---|---:|---:|---:|
| Online Retail | 0.70 | 0.64 | 2.07 |
| Dominick's | 0.81 | 0.76 | -0.15 |
| Food Demand | 0.24 | 0.13 | 0.07 |
| Historical | 0.88 | 0.74 | 2.08 |
| UCI | 0.31 | 0.12 | -0.15 |

[Stability figure](../appendix/stability.pdf) and [per-cell values](stability.csv).

**Reading.** Unstable clustering does not explain why similarity fails to beat random groups: the Dominick's groups are stable and have no advantage. The mean advantage on Online Retail and Historical comes mostly from Moirai 1.1.
