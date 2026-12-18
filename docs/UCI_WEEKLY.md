# UCI Sales Transactions Weekly: short-history protocol

## Source

UCI Machine Learning Repository, dataset 396, *Sales Transactions Dataset Weekly*
(Tan, San Lau and Yu, 2014; CC BY 4.0). The source has 811 products and 52 weekly
purchased quantities (`W0`..`W51`). The panel is complete: every product-week is
recorded, and zero means a recorded week without sales.

`demand-forecast prepare uci_weekly` downloads the archive from
`https://archive.ics.uci.edu/static/public/396/sales+transactions+dataset+weekly.zip`,
verifies its SHA-256 (`dededa20…0ba9`) and writes:

- the raw archive to `data/raw/uci_weekly/`;
- the validated cohort to `data/processed/v10/uci_weekly/`.

The ingestion code is `src/demand_forecasting/uci_weekly.py`.

The `MIN`, `MAX` and `Normalized 0..51` columns are discarded. They are computed from
all 52 weeks, including test targets, so using them would leak test information.

## Cohort

A product is retained if it has at least one positive quantity before the first
test origin (week 40). This keeps 804 of the 811 products. A product is forecast at an
origin only after its first sale (7 products are not yet eligible at origin 28).
There are no families or covariates.

Aggregate weekly quantity falls by about 30 % between weeks 24 and 26 (8,245 → 5,637).
The drop is kept as observed. All origins fall after this level shift, so the shift
lies inside the 26-week history window used at every origin.

## Short-history protocol (fixed before any study)

A single year of data cannot support the 52-week windows and annual seasonal lag used
for the other weekly datasets. The following settings are recorded in the processed
manifest (`short_history_protocol`, `season_length`). They apply to this dataset only.

| Setting | Other weekly datasets | UCI Weekly |
|---|---|---|
| Validation origins | 10, two weeks apart | 28, 30, ..., 36 (5) |
| Test origins | 10, two weeks apart | 40, 42, ..., 48 (5) |
| Horizon | 4 weeks | 4 weeks (last target: week 51) |
| Activity, ADI and Soft-DTW window | 52 weeks, bins of 2 | 26 weeks, bins of 2 |
| Inactive product (ADI) | 52 recorded zero weeks | 26 recorded zero weeks |
| Seasonal naive season | 52 weeks (annual) | 13 weeks (quarterly, ~3 months) |
| K candidates (validation-selected) | 4–128 | 4–128 |

Consequences, to be reported with any result:

- **The seasonal naive is quarterly.** One year of history has no annual lag. This
  baseline repeats the value from 13 weeks earlier and must be called "quarterly
  seasonal naive". It is not comparable with the annual seasonal naive elsewhere.
- **Inactivity is defined over 26 weeks.** This is a weaker definition. The number of
  inactive products at the test origins 40–48 is 7 to 15 (about 1 %), so UCI Weekly does
  not take part in the inactive/intermittent ablation; it uses the selected strategy.
- **Models see at most 28–48 weeks of history.** This is the intended short-history
  setting. It is not a defect.
- **The evaluation set is small** (804 products × 5 origins × 4 weeks), so
  its results are noisier than those of the larger weekly datasets.
- **Ratios are compared only within this dataset**, as for every dataset. MAEs are
  never pooled with other datasets.
- The dataset can be selected with `--datasets uci_weekly`. It is part of the
  default study.
