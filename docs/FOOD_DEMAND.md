# Food Demand dataset protocol

Data are obtained from the CSV files in
[Sainishitha11/Food_Demand_Forecasting](https://github.com/Sainishitha11/Food_Demand_Forecasting/tree/d669acf8d928a158714122fa4eaeaee9910e0185),
pinned at `d669acf8d928a158714122fa4eaeaee9910e0185`. File hashes are recorded in
`data/raw/food_demand/source.json`. The repository cites the Analytics Vidhya
Food Demand challenge through a Kaggle mirror. Its notebook's boosted-tree
results use a different protocol and are not comparable to this study.

## Cohort and observation semantics

The raw training file has 456,548 records over 145 weeks, 77 centres and 51 meals.
The forecasting unit is a centre–meal pair, not a meal pooled over centres.
There are 3,597 source pairs. The cohort (`data/processed/v10/food_demand`) contains 3,588
pairs with a positive observed order count before the first test origin (week 123); nine
later entrants are excluded without consulting their target values. A pair is forecast at an
origin only after its first observed order (32–35 pairs are not yet eligible at the first
validation origins). Fourteen meal
categories supply family labels. Prices and promotion covariates are excluded
from this demand-history experiment.

All recorded orders are positive (minimum 13). The source does not establish that
an absent centre–meal–week row represents zero orders. The source has 40,548
internal missing weeks; the selected cohort has 63,769 missing panel cells.
Consequently, absent cells remain NaN with a separate observation mask.

At each forecast origin, neural and clustering inputs use forward filling;
leading historical gaps use the first observed value available strictly before
that origin. This is a declared modelling assumption, not an observed order.
Labels and activity features use only observed data. No future observations enter
input filling. The cohorts, masks and file hashes are validated at load time.

## Temporal and calibration protocol

- Validation origins: 101, 103, ..., 119 (10); zero-based targets 101–122.
- Test origins: 123, 125, ..., 141 (10); targets 123–144.
- Horizon: four weeks. Soft-DTW uses 52 weeks with two-week bins.
- K, strategy, ensembles and gate follow [PROTOCOL_V10.md](PROTOCOL_V10.md).

For a new backend, K selection is repeated using that backend’s validation
forecasts under the same candidate policy. Identical K across backends is not
guaranteed.

At the first validation origin, 114 cohort series have no observed target in the
four-week horizon. Such series retain forecasts but do not receive an error
score for that horizon. Coverage and scored-product counts accompany results.
Common equations, bias direction, MAPE exclusions and costs are specified in
[EVALUATION.md](EVALUATION.md).

## What this dataset can establish

Since there are no reported zero orders, no pair is inactive or intermittent by ADI: about
99.4 % of pairs are regular and the rest (about 20 per origin, no observation in the
window) have no ADI category and stay grouped. Food Demand therefore does not take part
in the inactive/intermittent ablation. At order counts of at least 13, soft activity is also close to saturation;
volume and temporal features must carry any remaining discrimination. Missingness
and input imputation remain potential confounders. Aggregate errors score matched
observed-record subtotals, not complete centre or family demand.

## Execution

```bash
.venv-chronos/bin/demand-forecast prepare food_demand
.venv-chronos/bin/demand-forecast run food_demand --model chronos2 --phase validation
```

Preparation is idempotent and rejects changed frozen inputs.

