"""Protect context membership, model-cache separation and native quantile layout."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from demand_forecasting.datasets import load_cohort
from demand_forecasting.experiment import Study
from demand_forecasting.model import forecast

ROOT = Path(__file__).resolve().parents[1]


class RecordingForecaster:
    global_context = 15360

    def __init__(self):
        self.config = SimpleNamespace(quantiles=[.1, .2, .3, .4, .5, .6, .7, .8, .9])
        self.calls = []

    def predict_batch(self, contexts, **options):
        self.calls.append([np.array(x, copy=True) for x in contexts])
        assert options["return_quantiles"] and not options["use_symmetric_averaging"]
        for x in contexts:
            last = np.asarray(x)[..., -1]
            q = np.broadcast_to(last[..., None, None], (*last.shape, options["horizon"], 9)).copy()
            q += np.arange(9)-4
            yield SimpleNamespace(quantiles=q, forecast=np.full((*last.shape, options["horizon"]), 999))


def config():
    return yaml.safe_load((ROOT/"configs/timesfm3.yaml").read_text())


def test_complete_cluster_above_32_is_one_multivariate_task_and_rows_are_restored(tmp_path):
    history = load_cohort(ROOT, "historicas").y[:41, :30]
    groups = np.full(41, 8, dtype=int)
    groups[3] = 2
    pipe = RecordingForecaster()
    point, diag = forecast(pipe, history, groups, config(), tmp_path)
    assert len(pipe.calls) == 2
    assert pipe.calls[0][0].ndim == 1
    assert len(pipe.calls[1]) == 1 and pipe.calls[1][0].shape == (40, 30)
    np.testing.assert_array_equal(pipe.calls[1][0], history[groups == 8])
    np.testing.assert_array_equal(point, np.repeat(history[:, -1:], 4, axis=1))
    assert diag["max_context_products"] == 40 and not diag["independent_sharding"]
    with np.load(tmp_path/"quantiles.npz") as z:
        assert z["quantiles"].shape == (41, 9, 4)


def test_singletons_are_separate_contexts_in_the_same_batch():
    history = load_cohort(ROOT, "historicas").y[:4, :30]
    pipe = RecordingForecaster()
    forecast(pipe, history, np.arange(4), config())
    assert len(pipe.calls) == 1 and len(pipe.calls[0]) == 4
    assert all(x.ndim == 1 for x in pipe.calls[0])


def test_timesfm_never_imports_chronos_forecasts_and_uses_distinct_defaults(tmp_path):
    tfm, chronos = Study("historicas", tmp_path/"a", backend="timesfm3"), Study("historicas", tmp_path/"b")
    assert tfm.root != chronos.root and tfm.signature != chronos.signature


@pytest.mark.parametrize("groups", [np.array([-1, 0]), np.array([0.0, 1.0]), np.array([0])])
def test_invalid_groups_are_rejected_before_forward_pass(groups):
    pipe = RecordingForecaster()
    with pytest.raises(ValueError):
        forecast(pipe, np.ones((2, 4)), groups, config())
    assert not pipe.calls


def test_implicit_context_truncation_is_rejected():
    pipe = RecordingForecaster()
    pipe.global_context = 3
    with pytest.raises(ValueError, match="truncation"):
        forecast(pipe, np.ones((2, 4)), np.zeros(2, dtype=int), config())
    assert not pipe.calls


def test_backend_dispatch_rejects_unknown_models():
    with pytest.raises(ValueError, match="Unknown"):
        forecast(None, np.ones((1, 4)), np.array([0]), {"backend": "unknown"})
