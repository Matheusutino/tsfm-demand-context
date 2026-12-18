"""The memory-bounded Moirai scaler/attention reproduce the installed model on real data."""
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

pytest.importorskip("uni2ts")
ROOT = Path(__file__).resolve().parents[1]


def config():
    return yaml.safe_load((ROOT/"configs/moirai11.yaml").read_text())


def test_segment_scaler_equals_packed_std_scaler():
    from uni2ts.module.packed_scaler import PackedStdScaler
    from demand_forecasting.datasets import load_cohort
    from demand_forecasting.moirai_attention import segment_loc_scale
    y = load_cohort(ROOT, "online_retail").y
    series = y[np.flatnonzero(y[:, :96].sum(axis=1) > 0)[:24], :96]          # 24 real series, 6 patches of 16
    target = torch.as_tensor(series.reshape(24 * 6, 16), dtype=torch.float64)[None]
    observed = torch.ones_like(target, dtype=torch.bool)
    observed[0, ::7, 3:] = False                                              # partially observed patches
    variate = torch.arange(24).repeat_interleave(6)[None]
    sample = torch.ones_like(variate)
    sample[0, -6:] = 0                                                        # one padding block
    ref = PackedStdScaler()._get_loc_scale(target, observed, sample, variate)
    got = segment_loc_scale(target, observed, sample, variate, 1, 1e-5)
    for r, g in zip(ref, got):
        np.testing.assert_allclose(g.numpy(), r.numpy(), rtol=1e-12, atol=1e-12)


@pytest.mark.gpu
def test_blocked_packed_attention_matches_installed_moirai(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    cfg = config()
    snapshot = ROOT/cfg["model_cache"]/"models--Salesforce--moirai-1.1-R-base/snapshots"/cfg["model_revision"]
    if not (snapshot/"model.safetensors").exists():
        pytest.skip("Pinned Moirai checkpoint not cached")
    from uni2ts.model.moirai import MoiraiModule
    from demand_forecasting.datasets import load_cohort
    from demand_forecasting.moirai_backend import forecast, load_pipeline
    patched, path = load_pipeline(dict(cfg, query_chunk=64))                  # small blocks: many blocks per layer
    assert patched._blocked_packed_attention and patched._blocked_attention_layers > 0
    original = MoiraiModule.from_pretrained(path).to(device="cuda", dtype=torch.float32).eval()
    y = load_cohort(ROOT, "online_retail").y
    idx = np.flatnonzero(y[:, :84].sum(axis=1) > 0)[:80]
    groups = np.r_[np.zeros(36, int), np.ones(36, int), np.arange(2, 10)]   # two clusters + singletons
    for c in (84, 96):
        h = y[idx, :c].astype(np.float32)
        forecast(patched, h, groups, cfg, tmp_path)
        a = np.load(tmp_path/"quantiles.npz")["quantiles"]
        forecast(original, h, groups, cfg, tmp_path)
        b = np.load(tmp_path/"quantiles.npz")["quantiles"]
        np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-3)
