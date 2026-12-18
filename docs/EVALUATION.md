# Shared evaluation and computational costs

This specification applies to Chronos-2, TimesFM 3.0, Toto 2.0-313M and Moirai 1.1-R Base. Backend
adapters change inference only; grouping, temporal selection, point extraction,
mixture calibration and metric definitions are shared. Report each dataset and
native frequency separately. Metrics are computed in original demand units.

## Point forecasts and notation

Let $i=1,\ldots,N$ index products, $c\in\mathcal C$ index evaluation origins,
and $h=1,\ldots,H$ index forecast steps, with $H=4$. The point forecast is the
model median clipped at zero, $\hat y_{i,c+h}=\max(0,q_{0.5,i,c+h})$. Define
$e_{ich}=\hat y_{i,c+h}-y_{i,c+h}$ and $T=|\mathcal C|H$. Origins are two periods apart, so
neighbouring horizons share two targets. A product enters only the origins at which it is
eligible (after its first sale), so $T$ is per product in practice (see below). A positive signed error means overforecasting.

## Accuracy metrics

The primary metric is the mean per-product MAE across concatenated origins:

$$\mathrm{MAE}_{\mathrm{SKU}}=\frac1N\sum_{i=1}^N
\frac1T\sum_{c\in\mathcal C}\sum_{h=1}^H |e_{ich}|.$$

The additional metrics preserve equal product weights:

$$\mathrm{MSE}_{\mathrm{SKU}}=\frac1N\sum_i\frac1T\sum_{c,h}e_{ich}^2,
\qquad
\mathrm{RMSE}_{\mathrm{SKU}}=\frac1N\sum_i\sqrt{\frac1T\sum_{c,h}e_{ich}^2}.$$

Mean SKU RMSE squared is generally different from mean SKU MSE. MSE has squared
sales units; RMSE and MAE have sales units. They cannot be pooled across frequencies.

For MAPE, let $\mathcal P_i=\{(c,h):y_{i,c+h}\ne0\}$ restricted to observed
labels, and $\mathcal I_+=\{i:|\mathcal P_i|>0\}$. Then

$$\mathrm{MAPE}_{\mathrm{SKU}}=\frac{100}{|\mathcal I_+|}
\sum_{i\in\mathcal I_+}\frac1{|\mathcal P_i|}
\sum_{(c,h)\in\mathcal P_i}\left|\frac{e_{ich}}{y_{i,c+h}}\right|.$$

MAPE is a percentage. Zero labels are excluded without an artificial epsilon;
all-zero products do not contribute to MAPE. If no nonzero labels exist, MAPE is
undefined (empty CSV value). Report `mape_targets`, `mape_skus` and
`mape_zero_excluded`. MAPE can emphasize small positive demands and should be
interpreted alongside MAE and RMSE.

The signed bias follows the requested balanced-panel equation exactly:

$$\mathrm{ForecastBias}=\frac{1}{N|\mathcal C|H}
\sum_{i=1}^{N}\sum_{c\in\mathcal C}\sum_{h=1}^{H}
\left(\hat y_{i,c+h}-y_{i,c+h}\right).$$

Positive bias indicates overforecasting; negative bias indicates underforecasting.
Cancellation is possible, so small bias alone does not establish accurate forecasts.
The machine-readable column is `forecast_bias`.

## Unknown observations and aggregation

With missing labels, let $O_{ich}$ indicate a finite observed target and
$n_i=\sum_{c,h}O_{ich}$. Replace each product's denominator $T$ by $n_i$ in
RMSE, MSE and MAE; omit products with $n_i=0$ from that metric. Bias uses
$\sum O_{ich}e_{ich}/\sum O_{ich}$, a mean over observed cells. With unequal
coverage, this bias gives more weight to products with more observed labels.
Unknown labels never become zero demand. Input imputation never changes labels.

For a fully observed family $f$, $\hat Y_{f,c+h}=\sum_{i\in f}\hat y_{i,c+h}$
and $Y_{f,c+h}=\sum_{i\in f}y_{i,c+h}$. Family MAE is the mean of these
family-level MAEs. Total MAE applies the same operation to all products. For
Food Demand, both sums include exactly the same observed records in each cell;
these are **observed-record subtotals**, not estimates of complete family demand.
Coverage is exported separately. Online Retail II has no reliable family labels.

Soft-DTW contexts report the arithmetic mean of metrics evaluated separately for
each seed. Partition Ensemble first averages predictions and then scores that ensemble.
Mixtures are also scored after combining predictions. `per_seed.csv` retains
seed-level metrics; `per_origin.csv` scores each horizon separately;
`summary.csv` concatenates origins before scoring. `profiles.csv` uses profiles
constructed from history before the first origin of the split. Contrasts use MAE.

## Runtime and memory

Every study exports `stage_timings.csv`, `cost_summary.json` and a cost
table in `RESULTS.md`. Wall clocks use `time.monotonic`; CPU clocks use
`time.process_time` (current process, excluding separate child processes).

- `history_preparation`: historical extraction/imputation, cached once per origin.
- `clustering`: Soft-DTW representation distances and partition fitting for each origin, K and seed; recent-series construction is outside this timer.
- `model_load`: checkpoint loading and transfer, ending after CUDA synchronization.
- `inference`: synchronized backend forecast call, including backend quantile export.
- `forecast_pipeline`: inference plus point extraction and forecast serialization.
- `calibration_inclusive`: validation prediction preparation and gate fitting/selection/refit.
- `calibration_fit`: gate features, optimization, selection, refit and calibration output writing, excluding validation forecast preparation.
- `evaluation_inclusive`: prediction preparation, metrics, diagnostics and output writing.

Timers overlap: inference is contained in forecast pipeline, and forecasts may be
contained in calibration/evaluation. Do not sum these rows as total runtime.
`status.json` reports elapsed wall time for the current invocation, including
cache access, rather than accumulated runtime across restarts. Stage exports
summarize measured artifacts, including those generated in earlier invocations.
Missing timing fields remain missing; measured-record counts distinguish unknown
historical costs from measured zero. CUDA peak allocated/reserved bytes are reset
per forecast and reported alongside wall/CPU time. Model loading has a separate
timer; its peak memory is not included in per-forecast peaks. Raw-data ingestion
is a separate preparation command and is outside experiment runtime.

## Evidence and versioning

Accuracy optimization uses validation MAE only. Extra metrics are
reporting outcomes and do not change selection. Mixture calibrations of every ensemble
size freeze before test scoring. Foundation weights remain frozen; the
calibrated system includes supervised validation fitting. Test sets
had been inspected before, so comparisons are exploratory.

Outputs use `results/runs/v10/<batch>/<model>/<dataset>/`. A numerical change requires a new
output directory; missing metrics or timings are never silently backfilled.

GPU contention can change wall times substantially; `environment.json` records the
hardware. Timings describe one execution and are not isolated backend speed comparisons.

For Moirai 1.1, q50 is an empirical median from 1,024 native mixture samples
with a fixed per-history random-number policy. The neural forward pass runs on
GPU; native future-only sampling runs on CPU (up to 16 processes) and is included in
backend inference time. `sampling_seconds` is also retained in forecast diagnostics. See
[MOIRAI11.md](MOIRAI11.md) for the approximation, dependency and sampling details.

The same metrics apply to sixteen declared conditions. Global
Context contributes no accuracy rows if any required origin is resource- or
native-limit unavailable. Its attempted costs remain recorded. Classical forecast
costs are CPU measurements and overlap generic forecast-pipeline timers. Matched
random group and ensemble scores follow the same seed estimands as temporal
grouping. The complete rules are in [ABLATIONS.md](ABLATIONS.md).
