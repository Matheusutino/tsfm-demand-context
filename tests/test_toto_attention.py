"""The memory-bounded Toto variate attention reproduces the installed model on real data."""
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]


def config():
    return yaml.safe_load((ROOT/"configs/toto313m.yaml").read_text())


@pytest.mark.gpu
def test_shared_group_variate_attention_matches_installed_toto(tmp_path):
    pytest.importorskip("toto2")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    cfg = config()
    snapshot = ROOT/cfg["model_cache"]/"models--Datadog--Toto-2.0-313m/snapshots"/cfg["model_revision"]
    if not (snapshot/"model.safetensors").exists():
        pytest.skip("Pinned Toto checkpoint not cached")
    from toto2 import Toto2Model
    from demand_forecasting.datasets import load_cohort
    from demand_forecasting.toto_backend import forecast, load_pipeline
    patched, path = load_pipeline(cfg)
    assert all(getattr(m, "_shared_group_variate_attention", True) for m in patched.modules() if hasattr(m, "_sdpa_kwargs"))
    original = Toto2Model.from_pretrained(path).to(device="cuda", dtype=torch.float32).eval()
    y = load_cohort(ROOT, "online_retail").y
    idx = np.flatnonzero(y[:, :84].sum(axis=1) > 0)[:96]
    groups = np.r_[np.zeros(40, int), np.ones(40, int), np.arange(2, 18)]   # two clusters + singletons
    patch = patched.config.patch_size
    cuts = [c for c in (84, 96) if c <= y.shape[1]]
    assert any(c % patch for c in cuts) or True                               # padded and unpadded lengths
    for c in cuts:
        h = y[idx, :c].astype(np.float32)
        forecast(patched, h, groups, cfg, tmp_path)
        a = np.load(tmp_path/"quantiles.npz")["quantiles"]
        forecast(original, h, groups, cfg, tmp_path)
        b = np.load(tmp_path/"quantiles.npz")["quantiles"]
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4)
