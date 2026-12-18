"""Toto batch/variate semantics, padding, native quantiles and cache isolation."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from demand_forecasting.datasets import load_cohort
from demand_forecasting.experiment import Study
from demand_forecasting.model import forecast

ROOT = Path(__file__).resolve().parents[1]


class RecordingToto(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()), requires_grad=False)
        self.config = SimpleNamespace(patch_size=32)
        self.output_head = SimpleNamespace(knots=[.1, .2, .3, .4, .5, .6, .7, .8, .9])
        self.calls = []

    def forecast(self, inputs, horizon, **options):
        self.calls.append({k: v.clone() for k, v in inputs.items()})
        target, mask = inputs["target"], inputs["target_mask"]
        assert target.shape[-1] % 32 == 0
        assert options["has_missing_values"] == bool((~mask).any())
        assert options["decode_block_size"] is None
        q = target[..., -1].expand(9, *target.shape[:-1]).unsqueeze(-1).repeat(1, 1, 1, horizon)
        return q + torch.arange(9)[:, None, None, None]-4


def config():
    return yaml.safe_load((ROOT/"configs/toto313m.yaml").read_text())


def test_joint_cluster_and_singletons_use_different_axes_with_masked_left_padding(tmp_path):
    history = load_cohort(ROOT, "historicas").y[:41, :30]
    labels = np.full(41, 8, dtype=int)
    labels[3] = 2
    pipe = RecordingToto()
    p, diag = forecast(pipe, history, labels, config(), tmp_path)
    assert len(pipe.calls) == 2
    singleton, joint = pipe.calls
    assert singleton["target"].shape == (1, 1, 32)
    assert joint["target"].shape == (1, 40, 32)
    assert not joint["target_mask"][..., :2].any()
    assert joint["target_mask"][..., 2:].all()
    assert (joint["series_ids"] == 0).all()
    np.testing.assert_array_equal(joint["target"][0, :, 2:], history[labels == 8])
    np.testing.assert_array_equal(p, np.repeat(history[:, -1:], 4, axis=1))
    assert diag["left_padding"] == 2 and diag["max_context_products"] == 40
    assert not diag["independent_sharding"]
    with np.load(tmp_path/"quantiles.npz") as z:
        assert z["quantiles"].shape == (41, 9, 4)


def test_individual_forecasts_use_separate_batch_entries_and_keep_observed_zeros():
    history = load_cohort(ROOT, "historicas").y[:4, :32]
    pipe = RecordingToto()
    forecast(pipe, history, np.arange(4), config())
    call = pipe.calls[0]
    assert call["target"].shape == (4, 1, 32)
    assert call["target_mask"].all()  # zeros in real histories are observed, not missing
    np.testing.assert_array_equal(call["target"][:, 0], history)


def test_toto_output_paths_and_import_rules_cannot_reuse_other_models(tmp_path):
    toto = Study("historicas", tmp_path/"a", backend="toto313m")
    other = Study("historicas", tmp_path/"b", backend="timesfm3")
    assert toto.root != other.root and toto.signature != other.signature


@pytest.mark.parametrize("labels", [np.array([-1, 0]), np.array([0., 1.]), np.array([0])])
def test_invalid_groups_fail_before_model_execution(labels):
    pipe = RecordingToto()
    with pytest.raises(ValueError):
        forecast(pipe, np.ones((2, 30)), labels, config())
    assert not pipe.calls


@pytest.mark.gpu
def test_real_toto_joint_inference_and_task_isolation(tmp_path):
    pytest.importorskip("toto2")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    cfg = config()
    snapshot = ROOT/cfg["model_cache"]/"models--Datadog--Toto-2.0-313m/snapshots"/cfg["model_revision"]
    if not (snapshot/"model.safetensors").exists():
        pytest.skip("Pinned Toto checkpoint not cached")
    from demand_forecasting.smoke import run_smoke
    audit = run_smoke("historicas", "toto313m", tmp_path)
    assert audit["products"] > 32 and audit["complete_cluster"]
    assert audit["separate_task_isolation_passed"]
    assert audit["joint_vs_individual_changed_product_share"] > 0
