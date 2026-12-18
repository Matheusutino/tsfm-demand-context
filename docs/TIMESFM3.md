# TimesFM 3.0 backend

The optional backend uses Google's native PyTorch `TimesFM3Forecaster` with a
fixed checkpoint and source revision:

- Weights: `google/timesfm-3.0-pytorch`, revision `43046b85ec22d584a13f8098c2ed39c889e129c2`.
- Source: `google-research/timesfm`, commit `918df02c9d366b2145bc5876135fa2131d3ed2a6` (package 3.0.2).
- Configuration: `configs/timesfm3.yaml`.
- Adapter: `src/demand_forecasting/timesfm_backend.py`.

## Setup and execution

```bash
uv pip install --python .venv-chronos/bin/python -r requirements/timesfm3.lock --no-deps

.venv-chronos/bin/demand-forecast smoke historicas --model timesfm3
.venv-chronos/bin/demand-forecast run historicas --model timesfm3 --phase validation
```

The default remains `--model chronos2`. TimesFM 3 runs the same protocol as the other
backbones on all five datasets. The experiment fingerprint includes the complete model
configuration. Importing
Chronos predictions into a TimesFM execution is explicitly prohibited.

## Joint context semantics

A cluster is passed as one array of shape `[cluster_products, observed_history]`
inside one multivariate task. Singleton products are separate one-dimensional
tasks; they may share a compute batch without sharing variate attention.

The official `TimesFM3Evaluator` automatically chunks inputs above 32 variates.
This adapter deliberately uses the base `TimesFM3Forecaster`, preserving every
member of the original cluster. Unit tests verify this boundary and real-data
GPU tests exercise a complete cluster with more than 32 products. A cluster that
exceeds device capacity fails rather than being silently divided into independent
contexts. Histories beyond the native context limit are rejected rather than
silently truncated.

The model is frozen and runs in float32 on CUDA. The nine native quantiles are
converted from `[products, horizon, quantiles]` to the common output layout.
The point forecast is the native q50 head, clipped at zero as in the Chronos
baseline. Symmetric averaging, extra z-normalization, edge padding, and quantile
sorting are disabled explicitly. These settings are fixed before evaluation;
they were not chosen using test accuracy.

## Validation scope

`smoke` uses only observed history at the first validation origin, without scoring
future demand. It compares a complete real cluster with independent forecasts of
the same products and checks that adding a separate task does not affect the
cluster. Results include checkpoint/configuration, product rows, coverage,
prediction differences, wall time and CUDA memory under the batch's `smoke/timesfm3/`.
A smoke check establishes inference and context-sharing behaviour, not forecast accuracy.

## Official references and weights

- [Official implementation](https://github.com/google-research/timesfm).
- [Official model card](https://huggingface.co/google/timesfm-3.0-pytorch).
- [Multivariate architecture](https://research.google/blog/timesfm-3-a-zero-shot-foundation-model-for-multivariate-forecasting/).

The implementation is Apache-2.0; the downloaded TimesFM 3 pretrained weights use
the separate TimesFM Non-Commercial License v1.0. This integration is intended for
the research study and does not change the weight license.

## Shared methodology

Grouping, ensemble and calibrated-transfer equations are specified in
[METHODOLOGY.md](METHODOLOGY.md). All backends share the metric equations,
ForecastBias, MAPE coverage policy and timing definitions in
[EVALUATION.md](EVALUATION.md). The fifth dataset and its unknown-observation
policy are documented in [FOOD_DEMAND.md](FOOD_DEMAND.md).
