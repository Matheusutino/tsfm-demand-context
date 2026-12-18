# Moirai 1.1-R Base backend

Moirai supports joint multivariate inference through any-variate attention. The
adapter treats every product in a temporal cluster as a variate of one task.
Singleton products occupy separate batch entries and do not share context.
Clusters are never split into independent channel forecasts.

## Pinned model and implementation

- Backend identifier: `moirai11`.
- Checkpoint: `Salesforce/moirai-1.1-R-base` (the Base variant, approximately 91M parameters).
- Model revision: `a0358780de4cdd7ac7963b12ae9985d225d55026`.
- Official Uni2TS source revision: `cfd46d4510ed8896f263116f32928eede05b0a75`.
- Configuration: `configs/moirai11.yaml`.
- Complete environment lock: `requirements/moirai11.lock`.

The official source supports the 1.1 weights alongside newer releases. The adapter
uses the Moirai 1 module, not Moirai 2 or Moirai-MoE. Checkpoint and source revisions
are checked independently. Model parameters are frozen; CUDA float32 is required.

The [model card](https://huggingface.co/Salesforce/moirai-1.1-R-base/tree/a0358780de4cdd7ac7963b12ae9985d225d55026)
licenses the weights under CC-BY-NC-4.0. The
[Uni2TS source](https://github.com/SalesforceAIResearch/uni2ts/tree/cfd46d4510ed8896f263116f32928eede05b0a75)
uses Apache-2.0. See the [original paper](https://arxiv.org/abs/2402.02592) for
the architecture and distributional formulation.

## Isolated installation

The pinned upstream package requires PyTorch below 2.5, NumPy 1.26 and SciPy
1.11. This backend uses `.venv-moirai`, PyTorch 2.4.1 with CUDA 12.4, NumPy 1.26.4,
SciPy 1.11.4 and pandas 2.2.3. The other environments and their lockfiles are not
modified. The package's shared dependency lower bounds admit this compatible
stack; each backbone's tested versions remain fixed in its environment lock.

```bash
uv venv --python 3.12 .venv-moirai
uv pip install --python .venv-moirai/bin/python \
  -r requirements/moirai11.lock \
  --extra-index-url https://download.pytorch.org/whl/cu124 \
  --index-strategy unsafe-best-match
uv pip install --python .venv-moirai/bin/python -e . --no-deps
uv pip check --python .venv-moirai/bin/python

.venv-moirai/bin/demand-forecast smoke historicas --model moirai11
.venv-moirai/bin/demand-forecast run historicas --model moirai11 --phase validation
```

The same backend is available for all five datasets, using the same CLI and protocol.
No other model's predictions are imported as Moirai output.

## Tensor and temporal semantics

A joint task is `[1, history, products]`; independent tasks are `[batch, history, 1]`.
The pinned native `MoiraiForecast` converts this into packed temporal patches with
sample IDs, temporal IDs and variate IDs. Shared sample IDs enable context across
variates; batch entries remain independent. The model receives history strictly
before the origin, observed-value indicators and native padding masks. Future
slots contain masked placeholders, not actual labels.

Patch size is fixed at **16** for every dataset and condition, chosen before test
inspection. Automatic patch selection is disabled. The entire supplied history
is retained. Native left padding is unobserved; actual zero sales remain observed.
Food Demand uses the common past-only input imputation policy. The checkpoint's
512 temporal positions constrain patched time, not the number of products in a
cluster. Inputs exceeding that temporal limit are rejected rather than truncated.
Full cluster attention can still require substantial GPU memory; no hidden
independent partitioning or memory-driven patch changes are applied.

## Point forecasts and reproducible sampling

Unlike the quantile-output backends, Moirai 1.1 predicts a native mixture of
Student-t, narrow normal, negative-binomial and log-normal components. The adapter
uses **1,024 native distribution samples** to estimate quantiles 0.1 through 0.9
with linear interpolation. The nonnegative empirical q50 is the common point
forecast. This is a Monte Carlo estimate of the median, not an analytic quantile
head or a distribution mean.

The native GPU model computes the full joint conditional distribution. Only the
future distribution parameters are selected, preserving their values, and moved
to CPU for native probabilistic sampling. Per-product extraction is postprocessing;
it does not make neural inference independent by channel. Time diagnostics include
this sampling work; `sampling_seconds` is also recorded separately.

The random seed for each product is a BLAKE2b hash of the fixed base seed 1729
and its float32 historical input. It does not use future labels, partition seed,
group membership, task order or Python's randomized hash. Identical historical
inputs use common random numbers across conditions. Sampling restores the CPU
random-generator state and does not reseed unrelated CUDA tasks. This controls
batch/order noise while leaving finite-sample quantile approximation error.
The sampling count, seed policy and patch size are predefined inference settings,
not hyperparameters selected by test results.

## Common evaluation and limits

Grouping, Partition Ensemble and Activity-Weighted Ensemble Transfer follow
[METHODOLOGY.md](METHODOLOGY.md) and [NAMING.md](NAMING.md). Metric equations,
ForecastBias, MAPE exclusions, coverage and overlapping stage timers follow
[EVALUATION.md](EVALUATION.md). Calibration remains validation-only; the gate is
supervised even though the backbone is frozen.

The native distribution adapter uses private `_get_distr` from the pinned source
to avoid sampling discarded historical tokens. The source pin and adapter tests
protect that interface; upstream changes require explicit revalidation. Compare
Moirai's empirical quantile rule and environment versions explicitly with the
other backends. A shared protocol does not eliminate these backend differences.

## Memory-bounded packed attention

Moirai packs all variates of a task into one token sequence of length L. The packed
attention mask, the `PackedStdScaler` same-(sample, variate) indicator and the
per-layer binary variate bias are L×L tensors, which cannot be allocated for very large
contexts. `moirai_attention.py` computes the scaler with per-(sample, variate) segment sums,
passes a lazy packing mask, and evaluates every layer in blocks of queries
(`query_chunk`, default 256), rebuilding the original mask and binary bias per block
and attending to all keys and values. Weights, packing, sampling and keys are
unchanged. `tests/test_moirai_attention.py` checks the scaler exactly and the full
module on real Online Retail clusters (bit-identical quantiles in a 200-series check).

## Parallel sampling

Native sampling runs in a pool of up to 16 CPU processes when a call has at least 64 jobs.
Seeds are per product, so the quantiles are bitwise identical to serial sampling (tested on
real Online Retail and Food Demand calls); sampling is 4–5 times faster.
