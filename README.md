# Cross-Product Context for Demand Forecasting with Frozen Foundation Models

Does forecasting a product together with other products help a frozen time-series
foundation model? This repository compares individual forecasts with forecasts made
inside product groups (Soft-DTW, activity level, diverse and random groups), with all
products in one context, and with a validation-calibrated mixture of individual and
group forecasts (Activity-Weighted Ensemble Transfer).

- **Backbones:** Chronos-2, TimesFM 3.0, Toto 2.0-313M and Moirai 1.1-R Base, frozen,
  with no covariates and no fine-tuning.
- **Metric:** mean per-product MAE of the median forecast. MAEs are never pooled across datasets.
- **Calibration:** K, the inactive/intermittent strategy, mixture weights and gates are
  selected on validation only. Because the mixture layer is fitted on validation data,
  the calibrated system is not entirely zero-shot.

## Analysis

The report follows the Results section of the article. The central comparator is random grouping
with the same group sizes.

1. **Effectiveness of cross-series context.** Is joint forecasting better than individual forecasting?
2. **Context size and composition.** Does it matter which series are grouped, or how many?
3. **Demand characteristics.** Which types of products benefit from context?
4. **Combining individual and contextual forecasts.** Can context be used without taking all of its risk?
5. **Computational efficiency.** Do the gains justify the cost?

## Datasets

| Dataset | Products | Frequency | Validation / test origins |
|---|---:|---|---|
| Online Retail II | 4,347 | weekly | 10 / 10 |
| Dominick's | 1,270 | weekly | 10 / 10 |
| Food Demand (centre–meal pairs) | 3,588 | weekly | 10 / 10 |
| Historical Sales | 1,238 | monthly | 5 / 5 |
| UCI Sales Transactions Weekly | 804 | weekly (one year) | 5 / 5 |

All datasets use rolling origins two periods apart and a four-period horizon. A product is
forecast at an origin only after its first sale. See [the protocol](docs/PROTOCOL_V10.md).

## Quick start

```bash
bash scripts/reproduce.sh --install   # environments, tests, 20 studies, experiment E, report
```

`reproduce.sh` waits for free GPU memory, retries failed stages and resumes an interrupted
batch. A complete run took about 25 hours on one 32 GB GPU. Installation details per
backbone are in [requirements/README.md](requirements/README.md) and the backend documents.

## Results

| Path | Content |
|---|---|
| `results/runs/v10/main/` | 20 studies (4 backbones × 5 datasets): forecasts, calibrations, metrics |
| `results/runs/v10/criteria/` | Experiment E: activity-level and diverse groups |
| [`results/analysis/`](results/analysis/) | Five sections, as in the article, and an appendix |

Regenerate the analysis with `.venv-toto/bin/demand-forecast report`; see
[docs/ANALYSIS.md](docs/ANALYSIS.md) for what each table and figure contains.

## Documentation

| Document | Topic |
|---|---|
| [PROTOCOL_V10.md](docs/PROTOCOL_V10.md) | Active protocol: cohorts, origins, K, strategies, selection |
| [METHODOLOGY.md](docs/METHODOLOGY.md) | Grouping, ensembles, gate and equations |
| [ABLATIONS.md](docs/ABLATIONS.md) | Random controls, gate ablations, baselines, Global Context |
| [GROUPING_CRITERIA.md](docs/GROUPING_CRITERIA.md) | Experiment E: activity-level and diverse groups |
| [EVALUATION.md](docs/EVALUATION.md) | Metric equations, missing labels and timers |
| [ANALYSIS.md](docs/ANALYSIS.md) | Analysis outputs |
| [NAMING.md](docs/NAMING.md) | Method names and artifact keys |
| [RUN_ALL.md](docs/RUN_ALL.md) | Batch runner, resumption and logs |
| [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) | Data layout and cohorts |
| [FOOD_DEMAND.md](docs/FOOD_DEMAND.md), [UCI_WEEKLY.md](docs/UCI_WEEKLY.md) | Dataset-specific rules |
| [TIMESFM3.md](docs/TIMESFM3.md), [TOTO313M.md](docs/TOTO313M.md), [MOIRAI11.md](docs/MOIRAI11.md) | Backend adapters |

## Repository layout

```text
src/demand_forecasting/   active package (CLI: demand-forecast or python -m demand_forecasting)
configs/                  model settings and dataset catalogue
scripts/                  reproduce.sh, run_all.sh, run_criteria.sh
tests/                    unit, temporal-isolation and real-data GPU tests
requirements/             pinned environment locks
data/raw/, data/processed/  source files and validated cohorts (not distributed)
results/                  runs, cache and analyses
```

Run the tests with `.venv-chronos/bin/python -m pytest -q` (and likewise in `.venv-toto`
and `.venv-moirai`).
