# Toto 2.0-313M backend

The backend uses the official Datadog multivariate model, with frozen float32
weights, native q50 forecasts and complete cluster contexts.

- Checkpoint: `Datadog/Toto-2.0-313m`.
- Model revision: `a7bab288f5e95f8606f8306f86659357e1c001ef`.
- Source revision: `44ea4e88852228039564aa3e76fac26aafac0803` for both `toto-2`
  2.0.0 and `dd-unit-scaling` 0.1.0.
- Configuration: `configs/toto313m.yaml`.

The official release revision supports the existing PyTorch 2.9 CUDA stack.
The current upstream main branch has newer dependency requirements, so this
integration deliberately pins the release rather than tracking main.

## Isolated installation

GluonTS requires pandas below version 3, while the original experiment environment
uses pandas 3.1.1. Toto therefore uses `.venv-toto`, preserving `.venv-chronos`.

```bash
uv venv --python 3.12 .venv-toto
uv pip install --python .venv-toto/bin/python \
  -r requirements/toto313m.lock \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  --index-strategy unsafe-best-match
uv pip install --python .venv-toto/bin/python -e . --no-deps

.venv-toto/bin/demand-forecast smoke historicas --model toto313m
.venv-toto/bin/demand-forecast run historicas --model toto313m --phase validation
```

The same CLI supports all five datasets. Other models' predictions cannot be imported as
Toto forecasts. The environment records torch, NumPy, pandas and SciPy versions; these
environment differences between backbones must be kept in mind when comparing them.

## Multivariate and temporal semantics

Each cluster is a tensor `[1, products, history]`. All variates in that cluster
have the same `series_ids` value, enabling cross-variate attention. Independent
singletons are batched as `[products, 1, history]`, so they do not attend to each
other. A cluster is never partitioned into separate calls to reduce memory.

The native API requires context lengths divisible by the checkpoint's patch size
(32). The adapter left-pads to that boundary and passes a matching observation
mask. Real zero sales remain observed. The upstream model's documented final
context-patch mask policy remains unchanged; for histories shorter than one patch,
it may mark prefix padding in that final patch as observed. This behavior is
recorded in diagnostics and is not a replacement or alteration of sales records.
The last actual observation remains at the forecast boundary; no future targets
are supplied. Padding is an inference-format operation, not a synthetic dataset.

`decode_block_size=None` selects one-pass forecasting for the short experimental
horizon. Additional scaler fallback and real-space quantile caps are disabled.
The nine native output quantiles `[quantile, batch, variate, horizon]` are converted
to the common artifact layout. The q50 is clipped at zero, as in the other backends.

## Verification and scope

The real-data smoke uses a complete cluster above 32 products from the first
validation origin. It verifies sensitivity to related products and isolation of
an independent task. This is an inference check, not an accuracy comparison.

Unit tests cover tensor axes, group IDs, masked left padding, observed zeros,
native q50 extraction, row ordering and model-cache isolation. Optional CUDA tests
use the real cohort and pinned pretrained weights.

Official references: [implementation](https://github.com/DataDog/toto/tree/main/toto2),
[model card](https://huggingface.co/Datadog/Toto-2.0-313m).
The model weights and implementation use Apache-2.0.

## Shared methodology

Grouping, ensemble and calibrated-transfer equations are specified in
[METHODOLOGY.md](METHODOLOGY.md). All backends share the metric equations,
ForecastBias, MAPE coverage policy and timing definitions in
[EVALUATION.md](EVALUATION.md). The fifth dataset and its unknown-observation
policy are documented in [FOOD_DEMAND.md](FOOD_DEMAND.md).

## Memory-bounded variate attention

The installed decoder materialises an additive variate mask of shape
`[..., time, 1, n, n]` even when every variate of a task shares one group id. Each
task in this study is one complete cluster, so that mask is identically zero, and for
very large contexts (tens of thousands of series) it exhausts GPU memory.
`toto_attention.py` skips only that all-zero mask (variate layers are non-causal with
or without it) and keeps the installed time mask; tasks with differing ids keep the
original variate mask. `load_pipeline` also sets `expandable_segments:True`.
`tests/test_toto_attention.py` compares the adapter with the installed model on real
Online Retail clusters (bit-identical quantiles in a 200-series check).
