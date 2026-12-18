"""Metric estimands and cost accounting on frozen real forecasts."""
import json
from pathlib import Path

import numpy as np
import pytest

from demand_forecasting.experiment import ROOT
from demand_forecasting.controls import classical_forecast
from demand_forecasting.datasets import load_cohort
from demand_forecasting.metrics import metric_rows, metric_summary
from demand_forecasting.timing import export_timings


def real_forecast():
    """Seasonal naive on a real cohort: real labels, no stored model output needed."""
    y = load_cohort(ROOT, 'historicas').y
    return classical_forecast(y[:, :30], 'seasonal_naive', 4, 12), y[:, 30:34]


def test_metrics_match_complete_panel_equations():
    p, a = real_forecast()
    m = metric_rows(p, a)[0]
    e = p-a
    assert m['sku_rmse'] == pytest.approx(np.sqrt((e**2).mean(axis=1)).mean())
    assert m['sku_mse'] == pytest.approx((e**2).mean())
    assert m['sku_mae'] == pytest.approx(np.abs(e).mean())
    assert m['forecast_bias'] == pytest.approx(e.sum()/a.size)
    assert m['mape_zero_excluded'] == (a == 0).sum()
    per_sku = [np.mean(np.abs((pp[aa != 0]-aa[aa != 0])/aa[aa != 0]))*100
               for pp, aa in zip(p, a) if (aa != 0).any()]
    assert m['sku_mape'] == pytest.approx(np.mean(per_sku))


def test_unknown_labels_and_zero_mape():
    p, a = real_forecast()
    a = a.copy()
    a[0] = np.nan
    a[1, 0] = np.nan
    m = metric_rows(p, a)[0]
    assert m['scored_skus'] == len(a)-1
    assert m['forecast_bias'] == pytest.approx(np.nanmean(p-a))
    assert m['observed_targets'] == np.isfinite(a).sum()
    zeros = np.zeros_like(a)
    z = metric_rows(p, zeros)[0]
    assert np.isnan(z['sku_mape']) and z['mape_skus'] == 0
    with pytest.raises(ValueError, match='No observed'):
        metric_rows(p, np.full_like(a, np.nan))


def test_seed_metrics_do_not_score_mean_forecast():
    p, a = real_forecast()
    bank = np.stack([p, a])
    mean = metric_summary(bank, a)
    for key in ('sku_rmse', 'sku_mse', 'sku_mae', 'sku_mape', 'forecast_bias'):
        assert mean[key] == pytest.approx(np.mean([r[key] for r in metric_rows(bank, a)]))
    assert mean['sku_mse'] != pytest.approx(metric_summary(bank.mean(axis=0), a)['sku_mse'])


def test_timing_export_records_unknown_import_cost(tmp_path):
    marker = tmp_path/'forecasts/individual/0/0/30/complete.json'
    marker.parent.mkdir(parents=True)
    marker.write_text(json.dumps(dict(mode='imported', cutoff=30)))
    table = export_timings(tmp_path)
    assert len(table) == 1 and table.iloc[0]['mode'] == 'imported'
    assert table.iloc[0].wall_seconds is None
    costs = json.loads((tmp_path/'cost_summary.json').read_text())
    assert costs['stages']['forecast_reuse']['measured_wall_records'] == 0
