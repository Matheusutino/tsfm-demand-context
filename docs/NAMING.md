# Method terminology

Use operation-based English names in the methodology, figures and report tables.
The weighted method implemented in this study is **Activity-Weighted Ensemble
Transfer**.

| Method name | Definition | Persisted artifact key |
|---|---|---|
| Individual Context | Forecast each product using only its own history | `individual` |
| Cluster Context | Forecast products with complete within-cluster context; Soft-DTW supplies the temporal partitions | `softdtw` |
| Partition Ensemble | Average forecasts over alternative temporal partitions | `h2` |
| Equal Transfer | Combine Individual Context and Partition Ensemble predictions with weight 0.5 | `mix_half` |
| Global Transfer | Combine Individual Context and Partition Ensemble predictions with one validation-calibrated weight | `mix_fixed` |
| Activity-Weighted Ensemble Transfer | Combine Individual Context and Partition Ensemble predictions using product-specific weights calibrated from historical activity features | `mix_activity` |

## Additional control names

The protocol adds Matched Random Context, Matched Random Partition Ensemble,
Matched Random Equal Transfer, Matched Random Global Transfer, Matched Random
Activity-Weighted Ensemble Transfer, Volume-Only Ensemble Transfer, Fixed-Decay
Ensemble Transfer, Seasonal Naive, Moving Median and Global Context.
Their persisted keys and displayed labels are centralized in `naming.py`.
Definitions, calibration rules and availability are in [ABLATIONS.md](ABLATIONS.md).
Experiment E uses the prefixes `level_*` (activity-level groups) and `diverse_*` (diverse
groups) with the suffixes `context`, `ensemble`, `global_transfer` and `activity_transfer`;
see [GROUPING_CRITERIA.md](GROUPING_CRITERIA.md).

Short names used in the report: Random groups = `random_ensemble`, Soft-DTW groups = `h2`,
Activity-level groups = `level_ensemble`, Diverse groups = `diverse_ensemble`,
Activity-Weighted Transfer = `mix_activity`.

## Hard isolation and continuous weights

Inactive and intermittent products (by ADI at each origin) are grouped, forecast alone or grouped separately according to the selected strategy; see [PROTOCOL_V10.md](PROTOCOL_V10.md).
Unknown records do not establish inactivity.

Activity-Weighted Ensemble Transfer combines completed forecasts. For historical
features $z_{ic}$ and validation-fitted parameters, its product-specific weight is

$$w_{ic}=\sigma(\beta_0+\beta^\top z_{ic}),\qquad
\hat y^{\mathrm{AWET}}_{i,c+h}=(1-w_{ic})\hat y^{\mathrm{ind}}_{i,c+h}
+w_{ic}\hat y^{\mathrm{PE}}_{i,c+h}.$$

PE denotes Partition Ensemble. The weights do not change cluster membership or
remove products from their neighbours' inference contexts. The foundation model
remains frozen; the gate includes validation supervision. The current experiment
uses an ensemble on the shared-context side, hence “Ensemble” in the method name.
“Activity-Weighted Transfer” can describe the broader idea, but does not name an
additional separately evaluated condition in this implementation.
