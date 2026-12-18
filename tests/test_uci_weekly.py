"""UCI Sales Transactions Weekly ingestion and its short-history protocol."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from demand_forecasting import uci_weekly as U
from demand_forecasting.controls import classical_forecast

ROOT = Path(__file__).resolve().parents[1]


def frame(rows):
    data = {"Product_Code": [f"P{i}" for i in range(len(rows))]}
    data.update({f"W{w}": [r[w] for r in rows] for w in range(52)})
    data.update({"MIN": 0, "MAX": 99, **{f"Normalized {w}": 0.5 for w in range(52)}})
    return pd.DataFrame(data)


def test_panel_rules_and_leaky_columns_dropped():
    sold = np.ones(52)
    late = np.r_[np.zeros(32), np.ones(20)]                          # first sale at the first validation origin
    y, cohort, stats = U.make_panel(frame([sold, late, 2 * sold]))
    assert y.shape == (2, 52) and cohort.sku.tolist() == ["P0", "P2"]
    assert stats["excluded_not_sold_before_validation"] == 1
    assert "Normalized" in stats["discarded_columns"]


@pytest.mark.parametrize("bad", ["negative", "missing", "duplicate"])
def test_panel_validation(bad):
    f = frame([np.ones(52), np.ones(52)])
    if bad == "negative":
        f.loc[0, "W3"] = -1
    elif bad == "missing":
        f.loc[0, "W3"] = np.nan
    else:
        f.loc[1, "Product_Code"] = "P0"
    with pytest.raises(ValueError):
        U.make_panel(f)


def test_protocol_fits_one_year():
    cuts = U.CUTS["validation"] + U.CUTS["test"]
    assert min(cuts) - U.WINDOW >= 0 and max(cuts) + 4 <= U.WEEKS
    assert U.WINDOW % U.BIN == 0 and U.SEASON == 13


def test_quarterly_seasonal_naive_repeats_13_week_lag():
    history = np.arange(40, dtype=float)[None]
    np.testing.assert_array_equal(classical_forecast(history, "seasonal_naive", 4, U.SEASON)[0], [27, 28, 29, 30])


def test_processed_cohort_matches_protocol():
    if not (ROOT/"data/processed/v10/uci_weekly/manifest.json").exists():
        pytest.skip("UCI cohort not prepared")
    from demand_forecasting.datasets import load_cohort
    data = load_cohort(ROOT, "uci_weekly")
    m = data.manifest
    assert data.y.shape == (804, 52) and not data.has_missing
    assert m["season_length"] == 13 and m["window"] == 26
    from demand_forecasting.cohorts import ORIGINS
    assert m["cutoffs"] == ORIGINS["uci_weekly"]
    assert m["sources"]["raw"] == U.ARCHIVE_SHA256
    assert (data.y[:, :40] > 0).any(axis=1).all()
