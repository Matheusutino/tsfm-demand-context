# 4. Combining Individual and Contextual Forecasts

**Question:** Can the benefits of context be used without taking all of its risk?

## Combination strategies

Each transfer mixes the two forecasts: ŷ = (1 − w)·ŷ_Individual + w·ŷ_groups, with w fitted on validation only. Global Transfer uses one w per dataset × backbone; Activity-Weighted Transfer gives each product its own w from its sales history; Equal Transfer fixes w = 0.5.

### Summary over the 20 dataset × backbone cells

| Method | Mean gain over the 20 cells (%) | Worst cell (%) | Cells below Individual | Products worse than Individual (%, mean) |
|:---|---:|---:|---:|---:|
| Soft-DTW groups | +1.75 | -2.75 | 3/20 | 52.2 |
| Equal Transfer (w = 0.5) | +1.48 | -0.26 | 1/20 | 48.5 |
| Global Transfer, random groups | +1.87 | -0.56 | 1/20 | 48.8 |
| Global Transfer (one weight) | +1.88 | -0.06 | 1/20 | 47.1 |
| Activity-Weighted Transfer | +1.72 | +0.00 | 0/20 | 49.1 |

[Combination figure](combination.pdf). Each point pairs test gains from the same dataset and backbone. Points above the diagonal improve with transfer. The shaded quadrant marks losses over Individual that become gains. [Per-dataset values](combination.csv) and [validation weights](../appendix/REPORT.md).

**Reading.** One weight per dataset and backbone keeps the mean gain and almost removes the losses of whole cells.

## Product-level risk

For each product, the change of its test MAE relative to Individual is measured symmetrically, (MAE_method − MAE_Individual) / mean of the two (zero when both are zero), so products with a near-zero MAE do not produce infinite changes. Products are counted in five bands and the shares are averaged over the 20 dataset × backbone cells. The sums of improvements and worsenings are the total MAE decrease of the products that improve and the total increase of those that get worse, in % of the Individual MAE; their difference is the gain.

### Share of products by change of MAE (%), mean over the 20 cells

| Method | >10% higher | 1–10% higher | Within ±1% | 1–10% lower | >10% lower | Sum of improvements (% of Individual MAE) | Sum of worsenings (% of Individual MAE) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Random groups | 19.0 | 22.1 | 19.1 | 26.5 | 13.2 | 3.7 | 2.7 |
| Soft-DTW groups | 20.0 | 22.8 | 18.2 | 27.0 | 12.0 | 3.8 | 2.0 |
| Global Context | 23.9 | 22.3 | 16.3 | 23.8 | 13.6 | 3.7 | 4.9 |
| Global Transfer | 15.2 | 19.7 | 29.3 | 27.0 | 8.8 | 3.1 | 1.2 |
| Activity-Weighted Transfer | 12.9 | 18.9 | 34.2 | 26.1 | 7.9 | 2.8 | 1.0 |

[Product risk figure](risk.pdf). The left panel shows shares with higher MAE and the right panel shares with lower MAE. Each panel shows two thresholds for the symmetric change from Individual, with the same scale across panels. [Per-cell values](risk.csv).

**Reading.** Protecting the average does not protect every product: with one weight about a third of the products still get worse by more than 1%, against about 43% with the groups alone.

## Gate ablation

All variants combine Individual with the same groups, ŷ = (1 − w)·ŷ_Individual + w·ŷ_groups. Equal Transfer fixes w = 0.5; one weight (Global Transfer) fits a single w per dataset × backbone on validation, on the Soft-DTW or on random groups. The gates give each product its own weight w = sigmoid(β₀ + βᵀz) from past sales: the volume-only gate uses the historical log volume alone; the fixed-decay gate uses the four activity features with one decay shared by all products; in Activity-Weighted Transfer the decay adapts to each product's sales frequency. Decays and penalties are selected on later validation origins.

### Difference with one weight (points): mean over the five datasets (datasets where the variant wins)

| Gate − Global Transfer | Chronos-2 | TimesFM 3 | Toto 2.0 | Moirai 1.1 | Worst dataset × backbone |
|:---|---:|---:|---:|---:|---:|
| Equal Transfer (w = 0.5) | -0.17 (2/5) | -0.65 (2/5) | -0.87 (0/5) | +0.08 (2/5) | -3.19 |
| Fixed-decay gate | +0.08 (5/5) | -0.11 (3/5) | -0.07 (1/5) | +0.15 (4/5) | -1.61 |
| Volume-only gate | +0.01 (2/5) | -1.07 (3/5) | -0.07 (1/5) | +0.07 (4/5) | -6.04 |
| Activity-Weighted Transfer | +0.09 (5/5) | -0.81 (3/5) | -0.03 (2/5) | +0.12 (5/5) | -5.09 |

Ranks: `appendix`. Per-dataset values: `gate.csv`.

**Reading.** The per-product gate was a hypothesis, and it is not confirmed: no gate improves consistently on one weight, and the gates with volume or adaptive decay lose five to six points in their worst cell.
