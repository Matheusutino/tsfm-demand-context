"""Validate the monthly adapter against the actual provided workbook."""
from pathlib import Path

import numpy as np
import pytest

from demand_forecasting.weights import activity_features
from demand_forecasting.clustering import temporal_series
from demand_forecasting.datasets import CUTS, monthly_panel, read_sales

SOURCE = Path(__file__).resolve().parents[1]/"data/raw/Vendas Historicas.xlsx"


@pytest.fixture(scope="module")
def sales():
    if not SOURCE.exists():
        pytest.skip("User workbook is not available")
    return read_sales(SOURCE)


def test_pivot_summary_is_excluded_and_native_monthly_units_preserved(sales):
    frame, skipped = sales
    assert len(frame) == 32151
    assert frame.source_sheet.unique().tolist() == ["Sheet1"]
    assert skipped == ["Sheet2"]
    y, cohort, months, stats = monthly_panel(frame)
    assert y.shape == (len(cohort), 50)
    assert stats["source_skus"] == 1375
    assert cohort.family.nunique() == 5
    assert str(months[0].date()) == "2022-01-01"
    assert str(months[-1].date()) == "2026-02-01"
    assert (y[:, :30].sum(axis=1) > 0).all()
    assert np.isfinite(y).all() and (y >= 0).all()
    assert np.all(y == np.floor(y))


def test_temporal_windows_and_activity_features_ignore_future(sales):
    y, _, _, _ = monthly_panel(sales[0])
    changed = y.copy()
    changed[:, 30:] += 1e8
    original = temporal_series(y, 30, 12, 1)
    assert original.shape == (len(y), 12)
    np.testing.assert_array_equal(original, temporal_series(changed, 30, 12, 1))
    np.testing.assert_array_equal(activity_features(y, 30, 1)[0], activity_features(changed, 30, 1)[0])


def test_monthly_validation_and_test_targets_are_disjoint(sales):
    _, _, months, _ = monthly_panel(sales[0])
    validation = [t for c in CUTS["validation"] for t in range(c, c+4)]
    test = [t for c in CUTS["test"] for t in range(c, c+4)]
    assert validation == list(range(30, 38))
    assert test == list(range(38, 50))
    assert str(months[test[0]].date()) == "2025-03-01"
    assert max(validation) < min(test)


def test_adapter_fails_on_duplicate_or_negative_sales(sales):
    frame = sales[0].copy()
    frame.loc[1, ["codigo_produto", "data"]] = frame.loc[0, ["codigo_produto", "data"]].values
    with pytest.raises(ValueError, match="Duplicate"):
        monthly_panel(frame)
    frame = sales[0].copy()
    frame.loc[0, "quantidade"] = "-1"
    with pytest.raises(ValueError, match="nonnegative"):
        monthly_panel(frame)
