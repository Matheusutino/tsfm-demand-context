# Protocol v10: MAE, one split rule, one K rule

This is the active protocol. Where another document differs, this one prevails.
Only the final v10 results are kept in `results/`.

## Metric

The frozen models return the median (q50), which is the MAE-optimal point forecast.
Mean per-product MAE is used for K selection, mixture weights, gates and evaluation.
RMSE, MSE, MAPE and bias are reported only. MAEs are never pooled across datasets.

The gate minimises MAE with |e| smoothed as sqrt(e² + d²) − d, where d is 1% of the
Individual validation MAE (L-BFGS needs a gradient). The single weight of Global
Transfer minimises exact MAE.

## Cohorts and eligibility

One rule for the five datasets. A cohort holds the products with positive demand before the
first test origin (`data/processed/v10`, built by `demand-forecast prepare <dataset>` from the
parent cohort in `data/processed/<dataset>`). At an origin, a product is eligible only if it had positive
demand before that origin. Before that it is not forecast, grouped, used as context, used for
calibration or scored. The rule uses no information from the origin onwards.
The per-product MAE averages the origins at which the product is eligible.

## Train, validation and test

Rolling origins 2 periods apart, horizon 4, expanding history. Zero-based target periods, end-exclusive.

| Dataset | Products | Validation origins | Test origins | Validation targets | Test targets |
|---|---|---|---|---|---|
| Online Retail II | 4347 | 60, 62, ..., 78 (10) | 82, 84, ..., 100 (10) | 60-82 | 82-104 |
| Dominick's | 1270 | 60, 62, ..., 78 (10) | 82, 84, ..., 100 (10) | 60-82 | 82-104 |
| Food Demand | 3588 | 101, 103, ..., 119 (10) | 123, 125, ..., 141 (10) | 101-123 | 123-145 |
| Historical Sales (monthly) | 1238 | 26, 28, ..., 34 (5) | 38, 40, ..., 46 (5) | 26-38 | 38-50 |
| UCI Weekly | 804 | 28, 30, ..., 36 (5) | 40, 42, ..., 48 (5) | 28-40 | 40-52 |

Validation and test targets never overlap. Neighbouring origins share two of their four
targets, so inner periods count twice and origins are not independent.

Historical Sales and UCI Weekly have five origins per split because their series are short (50
months and 52 weeks). Each block of n origins spans 2n + 2 periods, so ten plus ten origins need 44
periods and would leave 6 months or 8 weeks of history before the first origin, less than the Soft-DTW
window (12 months, 26 weeks). Five plus five need 24 periods and leave 26 months or 28 weeks.

1. **Select on validation.** K and the strategy use all validation origins. The gate is fitted
   on the first half of the origins; its decay and penalty are selected on the later origins
   whose targets start after the fitting targets end. The origin that crosses the border takes
   part in neither (10 origins: fit 5, select 4; 5 origins: fit 2, select 2).
2. **Refit.** Weights and gates are refitted on all validation origins, then frozen.
3. **Test.** The context at the first test origin is train + validation. Later test origins
   also see earlier test periods, as in operation. Nothing is refitted on test.

Backbone weights are never trained. Grouped forecasts are averaged over the ten partitions and
scored once, so every contrast is one forecast against one forecast. Random k-fold is not used
because it would train on the future. Test periods had been inspected before (and include the
former validation blocks), so results are exploratory.

## Operational decisions

- Gate features are standardized over labelled products only.
- Global Context uses the eligible products. If it runs out of memory while other processes
  hold more than 3 GB, the study stops and is resumed later instead of excluding it.
- Moirai draws its samples in up to 16 CPU processes; seeds are per product, so results are
  bitwise identical to the serial version (tested).
- Every forecast is stored once complete, with its signature and hash, and reused by K
  selection, strategies, ensemble sizes, gates and experiment E. Re-running resumes.
- Forecasts of the five strategies share the clustered products' calls; scopes that leave out
  the same products share one cache.

## Grouping

- **Datasets:** Online Retail II, Dominick's, Historical Sales, Food Demand, UCI Weekly. H&M is out of scope.
- **Distance:** exact Soft-DTW matrix of all products, computed once per origin and shared
  by every backbone (`results/cache/softdtw/`). There are no reference products.
- **Inactive and intermittent products:** see the ablation below.
- **K:** 4, 8, 16, 32, 64 or 128 for every dataset, with no minimum group size. Selected per
  dataset and backbone by the validation MAE of the ten-partition Soft-DTW ensemble
  (ties go to the smaller K), under `inactive_individual`.
- **Partitions:** ten seeds. A seed only changes the k-medoids initialization.
- **Random control:** permutes the clustered products of each Soft-DTW partition, so K and
  group sizes match. It inherits the Soft-DTW K.
- **Sensitivity:** ensembles of 1, 3, 5 and 10 partitions; 10 is primary.
- **Stability:** Adjusted Rand Index between seeds and between consecutive origins
  (`group_stability.csv`), with group sizes.
- **Baselines (reference only):** Individual, Seasonal Naive and Moving Median.

## Ablation: inactive and intermittent products

> How does the treatment of inactive and intermittent series affect the forecasting
> performance of group-based contextualization in time series foundation models?

**Categories.** ADI = observed periods / periods with positive demand, on raw demand in the
Soft-DTW window (52 weeks, 26 for UCI, 12 months), recomputed at every origin from the past only.

| Category | ADI |
|---|---|
| Regular | < 1.32 |
| Intermittent or lumpy | 1.32 to finite |
| Inactive | infinite (no positive demand) |

1.32 is the cut-off of Syntetos, Boylan and Croston (2005, doi:10.1057/palgrave.jors.2601841),
derived there to choose between forecasting methods. It is a convention here and is never tuned.
The ratio approximates their mean inter-demand interval. A window with no observation (0/0, about 20
Food Demand products per origin) has no category: the product stays clustered and counts in the overall MAE.

**Scope.** Online Retail II, Dominick's and Historical Sales, which have representative numbers
in all three categories. UCI Weekly and Food Demand stay in the main study and use the selected
strategy, but do not take part in this ablation or in the selection.

| Strategy | Clustered | Left out |
|---|---|---|
| `inactive_individual` | all but inactive | inactive, forecast alone |
| `inactive_separate` | same partition and forecasts | inactive, in groups of their own |
| `intermittent_individual` | regular | intermittent and inactive, forecast alone |
| `intermittent_separate` | same partition and forecasts | intermittent and inactive, in groups of their own |
| `all_grouped` | all | none |

- Separate groups are balanced, random, no larger than the mean clustered group (rounded up),
  and identical in both arms. The random control permutes the clustered products only.
- K is selected under `inactive_individual` and shared, which may favour that strategy. With a
  fixed K, leaving products out also shrinks the groups, so sizes are reported.

**Selection in two phases.** `--phase validation` selects K and scores the five strategies for
every study and makes no test forecast. `select-strategy` then freezes one global strategy: the
lowest mean, over the 12 ablation cells with equal weight, of the validation MAE of the Soft-DTW
ensemble relative to Individual. Ties go to `inactive_individual`. `--phase test` requires that
file and checks it against the study's own validation results.

**Reporting.** Populations are fixed product x origin pairs, so all strategies score the same
targets. Reported: MAE, MAE relative to Individual (absolute values and differences only when the
denominator is zero), RMSE, bias, group sizes and category shares. `launch_artifacts` counts
intermittent products that would be regular if the window began at their first sale; it does not
change the rule. The studies themselves compute no tests; the
report adds exploratory tests and intervals ([ANALYSIS.md](ANALYSIS.md)). Test sets had been inspected before, so results are exploratory. Inactive products are about 0.1% of validation
error, so the overall MAE says little about their treatment: read the category tables.

Outputs: `strategy_validation.json`, `strategy_selection.json`, `strategy_ablation.csv`,
`group_sizes.csv`, `adi_categories.csv` and `group_stability.csv` per study; sections
2 and 3 of the report summarise them ([ANALYSIS.md](ANALYSIS.md)).

## Run

```bash
bash scripts/reproduce.sh          # add --install the first time
```

The run writes the study batches to `results/runs/v10/{main,criteria}` and the report to
`results/analysis/`. [Analysis outputs](ANALYSIS.md)
