# Additional baselines and ablations

The protocol contains the six core conditions plus ten controls: sixteen
conditions for every model and dataset, with the same cohorts, origins, horizon, point
rule, model settings and ensemble sizes 1/3/5/10. Experiment E adds two grouping criteria
([GROUPING_CRITERIA.md](GROUPING_CRITERIA.md)).

## Matched-random grouping

For each origin and seed, construct the Soft-DTW partition from past-only inputs.
Randomly permute its label vector across the clustered SKUs. Every labelled group
retains its exact cardinality and the same selected K. Randomization uses a
predefined seed sequence derived from the partition seed, origin, K and constant
731. It does not consult forecast targets or select favourable random draws.
Store both the permuted labels and a hash of the reference partition.

Evaluate five matched conditions:

| Condition | Description |
|---|---|
| Matched Random Context | Average seed-level metrics from random cluster contexts |
| Matched Random Partition Ensemble | Average random-partition forecasts before scoring |
| Matched Random Equal Transfer | Equal mixture of individual and random-ensemble predictions |
| Matched Random Global Transfer | Validation-calibrated global mixture weight |
| Matched Random Activity-Weighted Ensemble Transfer | Validation-calibrated product-specific activity weights |

Random transfer is fitted independently on its own validation predictions. It
uses the same origins, four decay multipliers, three penalties, optimizer,
initializations and refitting procedure as temporal activity transfer. Its
calibration is frozen before test evaluation. K is matched to the selected
Soft-DTW reference rather than reselected using random-partition test scores.

The principal grouping contrasts are Cluster Context versus Matched Random
Context, Partition Ensemble versus Matched Random Partition Ensemble, and
activity-weighted transfer versus its matched-random counterpart. Conditioning
on matched capacities controls context size without claiming an unrestricted
search for the best random-group configuration.

## Gate ablations

**Volume-Only Ensemble Transfer** uses a single feature,
$\log(1+\overline y_{i,<c})$, where the mean includes only observed historical
records. It has one slope plus an intercept. It has no activity feature, weighted
relative-volume feature, or activity-dependent decay hidden inside its input.

**Fixed-Decay Ensemble Transfer** retains the four activity/volume features but
replaces $\tau_{ic}=m/p_{ic}$ by one shared $\tau$. The predeclared candidates are
$\tau\in\{1,4,16,64\}$ native periods. The value is identical across products
and origins after selection. Exponential weights normalize over observed records.
This gives four candidate decays, matching the original multiplier-grid size.
It does not claim that the two candidate families span identical memories.

Both controls retain the penalized mean-SKU-MAE objective and bounded optimizer. They are
fitted on the first half of the validation origins, select the penalty (and fixed decay) on
the later origins, then are refitted on all validation origins. The volume control selects
among three penalties; the fixed-decay control evaluates twelve decay/penalty
pairs. Neither control updates backbone weights or accesses test labels for
selection. All ensemble-size calibrations, including random transfer, freeze
before test evaluation. These gate ablations reuse the temporal ensemble
predictions and require no additional foundation-model inference.

## Classical references

- **Seasonal Naive:** repeat the corresponding observation from the preceding season (52 weeks, 12 months, or 13 weeks for UCI).
- **Moving Median:** median of the last 4, 8 or 12 periods; one window per dataset, chosen on validation MAE.

These baselines are references only: they are shown for comparison but never used for selection or calibration.

These are CPU operations. They use the same cohort, origins, horizon and
past-only input imputation as the foundation-model conditions. Unknown targets stay
excluded from metrics and MAPE retains its zero-label exclusions. The seasonal
length follows the native frequency and is not selected using test errors.
Classical predictions are generated once per origin and reused across budgets.

## Global Context and feasibility

Global Context places every eligible SKU in one joint inference task,
using the full supplied historical window and unchanged model configuration.
It is distinct from Global Transfer, which is a shared mixture coefficient.
No subsampling, independent channel splitting, history truncation or memory-driven
patch changes are allowed.

The condition is evaluated only when forecasts are available for every
origin. A resource failure at any origin excludes Global Context from both
split summaries and all ensemble sizes; it does not produce a partially observed
accuracy comparison. `global_context.json` records attempts, elapsed wall/CPU
time, available scope, failure reason and peak memory when measured. Missing
global scores are not replaced with zeros or another forecast.

Native context-limit failures and CUDA/host memory failures are recorded as unavailable.
If memory runs out while other processes hold more than 3 GB of GPU memory, the study stops
and is resumed later instead of excluding the condition. Unrelated programming errors
propagate. Failures do not remove SKUs from the other conditions. In the final batch, Global
Context was available in all 20 studies.

Global predictions are attempted after all calibrated mixtures freeze. The
availability decision is a hardware/native-limit decision, not a test-error
selection rule. Shared GPU use can affect availability and timing; record the
execution context and do not interpret exclusion as a model accuracy result.

## Metrics, outputs and execution

All conditions use [the shared metrics](EVALUATION.md). Summaries retain per-SKU
MAE, RMSE, MSE, MAPE, ForecastBias, family/total MAE, profile analyses, seed/origin
records and paired contrasts. New contrasts explicitly compare
activity transfer against volume-only and fixed-decay controls. Seed-level
metrics and prediction ensembles keep their distinct estimands.

A study has 64 test-summary rows when Global Context is available (16 methods,
four ensemble sizes), or 60 when it is unavailable. Validation rows are retained
separately. The protocol declares all sixteen methods, while evaluation markers
identify the methods actually scored.  Costs include random label construction,
classical operations and unsuccessful global attempts; inclusive timers overlap.

```bash
bash scripts/reproduce.sh                              # complete study, experiment E, analysis
bash scripts/run_all.sh --dry-run --run-id preview     # inspect the commands only
```

