"""Numerical and temporal invariants of activity-based forecast transfer."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import check_grad

from demand_forecasting.weights import ( activity_features, blend, fit_fixed,
                                fit_gate, gate_objective, gate_weights)


def test_features_use_only_the_observed_past_and_include_old_sales():
    y = np.zeros((3, 104))
    y[0, 8:84:3] = 2
    y[1, :10] = 1
    original, tau = activity_features(y, 84, 2)
    changed = y.copy()
    changed[:, 84:] = 1e8
    np.testing.assert_array_equal(activity_features(changed, 84, 2)[0], original)
    assert np.isfinite(original).all() and np.isfinite(tau).all()
    assert original[1, 0] > 0  # sales older than 52 weeks still contribute
    assert tau[2] > tau[0]  # sparse product uses a longer time scale


def test_features_change_continuously_near_zero_sales():
    y = np.zeros((3, 84))
    y[0] = 1
    original, _ = activity_features(y, 84, 1)
    y[1, -1] = 1e-8
    modified, _ = activity_features(y, 84, 1)
    assert 0 < np.max(np.abs(modified-original)) < 1e-6


def test_gate_gradient_matches_concatenated_sku_mae():
    rng = np.random.default_rng(14)
    blocks = []
    for _ in range(2):
        x = np.column_stack([np.ones(5), rng.normal(size=(5, 4))])
        ind, cluster, actual = rng.uniform(0, 5, (3, 5, 4))
        blocks.append((x, ind, cluster, actual))
    beta = rng.normal(size=5)
    fun = lambda b: gate_objective(b, blocks, .01, 2)[0]
    jac = lambda b: gate_objective(b, blocks, .01, 2)[1]
    assert check_grad(fun, jac, beta) < 1e-6


def test_fixed_and_activity_can_find_useful_mixing_and_obey_bounds():
    x = np.zeros((6, 4))
    ind, cluster = np.zeros((6, 4)), np.full((6, 4), 10.)
    actual = np.full((6, 4), 3.)
    blocks = [(x, ind, cluster, actual)]
    fixed = fit_fixed(blocks)
    assert fixed["weight"] == pytest.approx(.3, abs=1e-6)
    fitted = fit_gate(blocks, .01)
    w = gate_weights(x, fitted)
    assert np.all((w >= 0) & (w <= 1))
    np.testing.assert_allclose(blend(ind, cluster, w), actual, atol=1e-4)
    np.testing.assert_array_equal(blend(ind, cluster, 0), ind)
    np.testing.assert_array_equal(blend(ind, cluster, 1), cluster)


def test_all_zero_series_and_constant_features_are_finite():
    x, tau = activity_features(np.zeros((5, 84)), 84, .5)
    np.testing.assert_array_equal(x, 0)
    assert np.isfinite(tau).all()
    zeros = np.zeros((5, 4))
    fitted = fit_gate([(x, zeros, zeros, zeros)], .01)
    assert np.isfinite(gate_weights(x, fitted)).all()


def test_fixed_weight_minimizes_mae_not_squared_error():
    ind, cluster = np.zeros((1, 4)), np.full((1, 4), 10.)
    actual = np.array([[2., 2., 2., 10.]])          # median 2 (MAE optimum), mean 4 (RMSE optimum)
    assert fit_fixed([(np.zeros((1, 4)), ind, cluster, actual)])["weight"] == pytest.approx(.2, abs=1e-3)
