# 1. Effectiveness of Cross-Series Context

**Question:** Is forecasting series jointly better than forecasting them individually?

## Overall accuracy

Individual forecasts each product alone and is the reference. Random groups and Soft-DTW groups are ensembles of ten partitions with the same group sizes; Global Context puts every eligible product in one context. Seasonal naive and moving median are classical references and do not use a backbone. Test split.

### MAE by dataset and backbone (not comparable across datasets)

| Dataset, backbone | Seasonal naive | Moving median | Individual | Random groups | Soft-DTW groups | Global Context |
|:---|---:|---:|---:|---:|---:|---:|
| Online Retail, Chronos-2 | 31.01 | 17.29 | 17.23 | 17.24 | 17.10 | 17.23 |
| Online Retail, TimesFM 3 | 31.01 | 17.29 | 18.48 | 16.81 | 16.95 | 18.94 |
| Online Retail, Toto 2.0 | 31.01 | 17.29 | 17.29 | 16.86 | 16.67 | 17.03 |
| Online Retail, Moirai 1.1 | 31.01 | 17.29 | 17.64 | 19.38 | 18.12 | 20.05 |
| Dominick's, Chronos-2 | 199.73 | 91.61 | 91.31 | 91.16 | 91.05 | 91.08 |
| Dominick's, TimesFM 3 | 199.73 | 91.61 | 91.26 | 89.93 | 91.00 | 91.12 |
| Dominick's, Toto 2.0 | 199.73 | 91.61 | 95.34 | 88.63 | 89.13 | 88.66 |
| Dominick's, Moirai 1.1 | 199.73 | 91.61 | 92.01 | 92.81 | 91.90 | 93.15 |
| Food Demand, Chronos-2 | 131.96 | 84.84 | 84.22 | 84.87 | 84.74 | 84.87 |
| Food Demand, TimesFM 3 | 131.96 | 84.84 | 83.47 | 81.78 | 81.72 | 93.27 |
| Food Demand, Toto 2.0 | 131.96 | 84.84 | 82.52 | 81.17 | 81.32 | 81.23 |
| Food Demand, Moirai 1.1 | 131.96 | 84.84 | 83.70 | 83.27 | 83.09 | 83.27 |
| Historical, Chronos-2 | 84.30 | 58.52 | 52.23 | 50.48 | 50.19 | 50.47 |
| Historical, TimesFM 3 | 84.30 | 58.52 | 51.49 | 51.62 | 51.68 | 52.42 |
| Historical, Toto 2.0 | 84.30 | 58.52 | 53.05 | 49.69 | 49.89 | 50.04 |
| Historical, Moirai 1.1 | 84.30 | 58.52 | 53.48 | 57.81 | 53.38 | 62.30 |
| UCI, Chronos-2 | 2.84 | 2.23 | 2.20 | 2.18 | 2.18 | 2.17 |
| UCI, TimesFM 3 | 2.84 | 2.23 | 2.19 | 2.16 | 2.17 | 2.18 |
| UCI, Toto 2.0 | 2.84 | 2.23 | 2.18 | 2.13 | 2.14 | 2.13 |
| UCI, Moirai 1.1 | 2.84 | 2.23 | 2.20 | 2.18 | 2.18 | 2.19 |

### Gain over Individual (%), mean over the five datasets

| Method | Chronos-2 | TimesFM 3 | Toto 2.0 | Moirai 1.1 |
|:---|---:|---:|---:|---:|
| Seasonal naive | -69.19 | -67.71 | -67.65 | -67.44 |
| Moving median | -2.97 | -2.26 | -2.33 | -1.93 |
| Random groups | +0.76 | +2.71 | +3.90 | -3.50 |
| Soft-DTW groups | +1.09 | +2.21 | +3.86 | -0.15 |
| Global Context | +0.89 | -3.16 | +3.54 | -6.05 |

[Effectiveness figure](effectiveness.pdf). Open circles show the five dataset gains. Diamonds mark their means, and horizontal lines span the observed minimum and maximum. The zero line marks Individual. [Exact per-dataset values](overall.csv).

**Reading.** Context can improve a frozen model, but the benefit depends on the model: Toto 2.0 gains on every dataset, Chronos-2 gains little, TimesFM 3 gains with bounded groups and loses with Global Context, and Moirai 1.1 loses on average with all three.
