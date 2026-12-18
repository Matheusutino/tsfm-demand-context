# Reproducibility and data

The active package is installed from `src/` using `pyproject.toml`. Each backbone has a
pinned environment lock in `requirements/` ([README](../requirements/README.md)). Every study
stores its protocol, source snapshot, input fingerprints and metrics. Datasets and model
weights are not redistributed.

## Data layout

```text
data/raw/                 source files (Online Retail II, Dominick's, Food Demand, UCI Weekly,
                          and the Historical Sales workbook "Vendas Historicas.xlsx")
data/processed/<dataset>/ parent cohorts of Online Retail II, Dominick's and Historical Sales
data/processed/v10/       cohorts used by the experiment
data/foundation_models/   pinned model cache
```

Each `data/processed/v10/<dataset>/` contains `panel.npy`, `cohort.parquet`, `manifest.json`
and, where applicable, `calendar.csv` and `observed_mask.npy`. The manifest records
frequency, horizon, origins, Soft-DTW window and bin size, the cohort rule, the parent
manifest hash and file hashes. The loader checks hashes and dimensions.
`demand-forecast prepare <dataset>` builds a cohort; `demand-forecast check` validates
hashes, split boundaries and model configurations.

## Cohorts

One rule for all datasets: a cohort holds the products with positive demand before the
first test origin, and a product is forecast at an origin only after its first sale
([PROTOCOL_V10.md](PROTOCOL_V10.md)).

- **Online Retail II** (4,347 products) and **Dominick's** (1,270 products; three categories,
  with its documented collection anomaly kept in the history) are restricted from their
  parent cohorts. Online Retail II has no reliable family labels, so its family MAE is empty.
- **Historical Sales** (monthly, January 2022 to February 2026): only the transaction sheet
  of the workbook is used. Of 1,375 source products, 1,238 sold before March 2025 (the first
  test origin). Missing product-month cells are zero sales; inventory availability is
  unknown. Validation targets cover March 2024–February 2025 and test targets March
  2025–February 2026.
- **Food Demand** and **UCI Weekly**: see [FOOD_DEMAND.md](FOOD_DEMAND.md) and
  [UCI_WEEKLY.md](UCI_WEEKLY.md).

## Executions

Every forecast is computed on CUDA inside its own study directory and stored with its
signature and hash; other studies are never imported. A filesystem lock prevents duplicate
writers. Calibrations use validation only and keep all candidate scores, selected settings
and final weights. Changing input hashes or numerical source code requires a new output
directory. The batch runner, logs and resumption are described in [RUN_ALL.md](RUN_ALL.md);
methods in [METHODOLOGY.md](METHODOLOGY.md) and [ABLATIONS.md](ABLATIONS.md); backends in
[TIMESFM3.md](TIMESFM3.md), [TOTO313M.md](TOTO313M.md) and [MOIRAI11.md](MOIRAI11.md).
