# Grouping-criterion extension (experiment E)

## Question

Soft-DTW partitions (products with similar recent demand *shape*) do not consistently
beat a matched random partition. This extension tests whether another membership rule
does better. Two rules are compared with Soft-DTW
and the matched random control:

| Partition | Membership rule | Key prefix |
|---|---|---|
| Soft-DTW | similar z-normalised recent shape | `softdtw`, `h2`, `mix_*` |
| **Activity level** | similar recent activity/volume: mean of log1p(demand) over the activity window | `level_*` |
| **Diverse** (anti-clustering) | each group receives every Soft-DTW cluster in proportion to its size | `diverse_*` |
| Matched random | random permutation of Soft-DTW labels | `random_*` |

Implementation: `src/demand_forecasting/grouping_criteria.py`. The study is run with
`scripts/run_criteria.sh` or `demand-forecast criteria`.

## Matching

Every new partition is built from the Soft-DTW partition of the same origin, seed and
K, and keeps its exact group capacities. Only membership changes, so differences
from Soft-DTW and from the random control cannot come from context size or from the
number of groups. K is the validation-selected K.

- **Activity level.** Products are ordered by recent activity level (seeded random
  tie-break) and fill the groups in consecutive blocks. Groups are visited in a seeded
  random order. Each group covers a disjoint interval of activity level. Products with
  no recent sales share the lowest blocks.
- **Diverse.** Products are ordered by Soft-DTW cluster and assigned one at a time to
  the group with the largest allocation deficit. Every group therefore holds each
  Soft-DTW cluster within one product of its proportional share.

## A property of the random control

With large groups, a random permutation already spreads every Soft-DTW cluster almost
proportionally across groups. The labels record the share of within-group pairs that
belong to the same Soft-DTW cluster (`same_softdtw_cluster_pair_share`; Soft-DTW = 1).
Diverse and random partitions are therefore nearly identical, except when groups are
small (large K). The matched random control is already a high-diversity partition; the
Diverse condition makes this explicit and removes the remaining sampling variation.

## Conditions and calibration

For each criterion, four conditions mirror the main strategies:

- Context: per-seed metrics are averaged.
- Partition Ensemble: the forecasts of 1, 3, 5 or 10 partitions are averaged (10 is primary).
- Global Transfer: one mixture weight.
- Activity-Weighted Transfer: the main gate, decay grid and penalties.

The Global Transfer weight and the activity gate are refitted for each criterion on
validation origins only. They are frozen (`calibrations_complete.json`) before any
test origin is forecast.

## Reference reuse and provenance

The completed v10 study is read only. Before any artifact is reused, the extension
checks the following:

- The reference protocol signature equals the v10 signature recomputed for the same
  cohort and configuration.
- The reference status is `complete`.
- Every reused Individual Context forecast and Soft-DTW label matches its recorded
  signature and SHA-256.
- The reused evaluated Individual predictions agree with the reference forecasts.

New forecasts, labels, calibrations, metrics and frozen source are written to
`results/runs/v10/criteria/<backbone>/<dataset>/`, and `criteria-collect` writes
`batch_summary.csv`. `demand-forecast report` reads it with the main batch ([ANALYSIS.md](ANALYSIS.md)).

