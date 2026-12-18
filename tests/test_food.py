"""Real-source ingestion and unknown-demand policies; no synthetic experiments."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import check_grad

from demand_forecasting.datasets import load_cohort
from demand_forecasting.food import make_panel
from demand_forecasting.missing import impute_history, inactive_observed, observed_subtotals
from demand_forecasting.weights import activity_features, gate_objective, fit_fixed, fit_gate, gate_weights, mae_per_sku

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def raw():
    folder = ROOT/"data/raw/food_demand"
    if not (folder/"train.csv").exists():
        pytest.skip("Prepare the pinned real Food Demand source first")
    return tuple(pd.read_csv(folder/name) for name in ["train.csv", "meal_info.csv", "fulfilment_center_info.csv"])


def test_real_panel_has_centre_meal_rows_and_preserves_unknown_cells(raw):
    y, observed, cohort, stats = make_panel(*raw)
    assert y.shape == observed.shape == (3588, 145)
    assert len(cohort) == 3588 and cohort.sku.is_unique
    assert stats["raw_rows"] == 456548 and stats["source_pairs"] == 3597
    assert stats["source_internal_missing_weeks"] == 40548
    assert stats["observed_zero_orders"] == 0
    assert np.isnan(y[~observed]).all() and (y[observed] > 0).all()
    assert observed[:, :125].any(axis=1).all()
    assert cohort.family.nunique() == 14


def test_cohort_and_past_do_not_change_when_future_sales_change(raw):
    before, mask, cohort, _ = make_panel(*raw)
    altered = raw[0].copy()
    altered.loc[altered.week > 125, "num_orders"] *= 100
    after, after_mask, after_cohort, _ = make_panel(altered, *raw[1:])
    np.testing.assert_array_equal(before[:, :125], after[:, :125])
    np.testing.assert_array_equal(mask, after_mask)
    pd.testing.assert_frame_equal(cohort, after_cohort)


def test_imputation_and_features_use_observed_past_without_modifying_labels():
    y = np.array([[np.nan, 10., np.nan, 20., 999.], [2., np.nan, 4., np.nan, 999.]])
    original = y.copy()
    np.testing.assert_array_equal(impute_history(y, 4), [[10, 10, 10, 20], [2, 2, 4, 4]])
    x, _ = activity_features(y, 4, 1)
    y[:, 4] = 1e9
    np.testing.assert_array_equal(activity_features(y, 4, 1)[0], x)
    np.testing.assert_array_equal(y[:, :4], original[:, :4])
    assert not np.allclose(x, activity_features(np.nan_to_num(y), 4, 1)[0])


def test_unknown_is_not_inactivity_and_empty_labels_are_not_zero_error():
    y = np.array([[np.nan, np.nan], [0., 0.], [0., np.nan], [1., 0.]])
    np.testing.assert_array_equal(inactive_observed(y, 2, 2), [False, True, False, False])
    actual = np.array([[3., np.nan], [np.nan, np.nan]])
    e = mae_per_sku(np.array([[5., 1e9], [1., 1.]]), actual)
    assert e[0] == 2 and np.isnan(e[1])


def test_masked_gate_gradient_matches_observed_product_objective():
    rng = np.random.default_rng(9)
    blocks = []
    for _ in range(2):
        x = np.column_stack([np.ones(5), rng.normal(size=(5, 4))])
        ind, joint, actual = rng.uniform(0, 10, size=(3, 5, 4))
        actual[0, :] = np.nan
        actual[1, :2] = np.nan
        blocks.append((x, ind, joint, actual))
    b = rng.normal(size=5)
    assert check_grad(lambda v: gate_objective(v, blocks, .01, 3)[0],
                      lambda v: gate_objective(v, blocks, .01, 3)[1], b) < 1e-6
    fixed = fit_fixed(blocks)
    fitted = fit_gate([(x[:, 1:], ind, joint, actual) for x, ind, joint, actual in blocks], .01)
    assert 0 <= fixed["weight"] <= 1
    assert np.isfinite(gate_weights(blocks[0][0][:, 1:], fitted)).all()


def test_observed_subtotals_never_compare_partial_labels_with_complete_forecasts():
    actual = np.array([[2., np.nan], [np.nan, 5.]])
    p, a, count = observed_subtotals(np.array([[3., 100.], [100., 7.]]), actual, np.array([0, 0]))
    np.testing.assert_array_equal(p, [[3, 7]])
    np.testing.assert_array_equal(a, [[2, 5]])
    np.testing.assert_array_equal(count, [[1, 1]])


def test_real_loader_preserves_mask_and_h1_does_not_manufacture_zero_sales(raw):
    data = load_cohort(ROOT, "food_demand")
    assert data.has_missing and data.observed.shape == data.y.shape
    for c in [125, 129, 133, 137, 141]:
        assert not inactive_observed(data.y, c, 52).any()
