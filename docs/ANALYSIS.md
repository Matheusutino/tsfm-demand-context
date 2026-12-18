# Analysis

`demand-forecast report` reads the completed batches `results/runs/v10/main` and
`results/runs/v10/criteria` and writes `results/analysis/` (`src/demand_forecasting/report.py`).
It runs on the CPU from
the stored forecasts and needs matplotlib, which is installed in `.venv-toto` (or
`pip install -e .[analysis]`):

```bash
.venv-toto/bin/demand-forecast report
```

The report follows the Results section of the article: five sections, each with one question, and
one appendix. It looks for the conditions under which context works, not for a single best method.
The primary results use the test split and ten partitions. Section 2 includes the validation sweep
used to select K with inactive products forecast alone, along with the exploratory test sweep under
`all_grouped` when available. Test periods had been
inspected before, so results are exploratory. Figures are 5.5-inch vector PDFs with embedded TrueType fonts, matching the text width in the
[ICLR 2026 template](https://github.com/ICLR/Master-Template/blob/master/iclr2026/iclr2026_conference.sty).
The report uses short panel labels, common scales for direct comparisons and explicit references to
Individual. The figure captions, exact tables and source values are linked from each section.

## Conventions

The gain of a method is computed within one dataset × backbone cell; MAEs are never pooled:

gain (%) = 100 · (1 − MAE_method / MAE_Individual)

Differences between methods are in percentage points of the Individual MAE. "Soft-DTW groups" is
always the ten-partition ensemble (`h2`) and is compared with the ten-partition random ensemble
(`random_ensemble`), which has exactly the same group sizes.

Means over datasets are means of percentages, never pooled MAEs.

The reported MAE is a mean over products of Σ|error|/n_i, so it splits exactly into one term per
product × origin pair. The report checks that the terms reproduce every reported MAE and uses
them for the ADI-category contributions and the origin bootstrap.

## Sections

| Directory | Question | Figures | Tables |
|---|---|---|---|
| `1_effectiveness` | Is joint forecasting better than individual forecasting? | `effectiveness.pdf` shows the spread and mean of the five dataset gains per backbone and context method | Test MAE and mean gains |
| `2_context` | Does it matter which series are grouped, or how many? | `group_size.pdf` shows the available test sweep, and `group_size_validation.pdf` shows the validation sweep | Gains by criterion, paired differences vs random groups, bounded groups vs Global Context and partition stability |
| `3_demand` | Which types of products benefit? | — | Product and MAE shares, signed contributions for Soft-DTW groups, Global Context and Activity-Weighted Transfer, and treatments of irregular demand |
| `4_combination` | Can context be used without taking all of its risk? | `combination.pdf` pairs test gains with and without transfer. `risk.pdf` shows shares of products affected at two thresholds | Transfer gains, risk shares and gate ablations |
| `5_efficiency` | Do the gains justify the cost? | `cost_tradeoff.pdf` separates one context from groups and transfers with a shared gain scale | Gains with 1, 3, 5 or 10 partitions, wall time and peak GPU memory |
| `appendix` | What supports the results in each section? | `stability.pdf` shows stability vs gain. `partitions_gain.pdf` shows additional gains at each budget step | MAE by origin, variance, gain by K, gains within categories, weights, validation vs test, remaining controls, ranks, tests and intervals |

Each directory has a `REPORT.md` with the captions, tables and links to the CSV values.

## Context-size sensitivity on test

```bash
.venv-toto/bin/demand-forecast context-size-test
```

Use `--dry-run` to count the outstanding partition forecasts before reserving a GPU.
The command uses the study's separate model environments and completed v10 runs. It
evaluates the original v10 K grid on the frozen test origins with `all_grouped`,
reuse of Individual and Global Context forecasts, and ten partitions per bounded K.
The validation-selected K remains the primary comparison. The sweep is exploratory.
Run the same command to resume. The CSV and PDF are written to
`results/runs/v10_context_size_test/`. The next `demand-forecast report` for the main v10 batch
includes the test figure and its CSV in `results/analysis/2_context/`. If the sweep run is
absent, the report can reuse the published test CSV already in that directory.

## Statistics

All of it is in the appendix and is exploratory; the readings of the five sections do not rest on
p-values.

- **Ranks across cells (`ranks.csv`, `gate_ranks.csv`):** methods are ranked by the mean
  MAE of each dataset × backbone cell. The appendix lists the Friedman test over the 20 cells,
  the Nemenyi critical difference at 0.05 (Demšar, 2006) and the groups with rank spans below
  it. Ranks depend on the set of methods compared.
- **Pairwise contrasts across cells (`wilcoxon.csv`):** paired two-sided Wilcoxon signed-rank tests on the mean MAE of
  each dataset × backbone cell (20 cells, 12 for the strategies), applied to log(MAE_A / MAE_B)
  because MAE scales differ by a factor of 40 between datasets; zero differences are dropped and
  p-values are Holm-adjusted within each family. The four backbones of a dataset share its data,
  so the cells are not fully independent, and with five datasets no per-backbone test can reach 0.05.
- **Within cells (`intervals.csv`):** random groups vs Individual, Soft-DTW vs random groups and
  Global Transfer vs Individual. Per origin, the cross-sectional error sum absorbs shocks common to
  all products; origins are resampled in moving blocks of two (neighbouring origins share two of
  four targets) and the contrast is recomputed as a ratio of sums, in the spirit of panel
  Diebold–Mariano tests. Intervals are 95% percentile intervals without multiplicity adjustment and
  describe precision, not confirmation. Monthly and UCI cells have five origins, so their intervals
  are wide.

## Notes

- ADI categories are computed at each origin from the past only. Inactive products have a near-zero
  MAE, so their relative changes (appendix) are large but negligible in absolute terms.
- Gate weights of Activity-Weighted Transfer are recovered exactly from the stored forecasts as
  w = ⟨ŷ_mix − ŷ_ind, ŷ_ens − ŷ_ind⟩ / ‖ŷ_ens − ŷ_ind‖².
- A product is "worse" when its test MAE exceeds its Individual MAE by more than a relative 1e-9;
  products with no observed target are excluded.
