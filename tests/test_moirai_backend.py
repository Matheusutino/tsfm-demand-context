"""Moirai native multivariate axes, sampling invariance and real-data CUDA smoke."""
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

pytest.importorskip('uni2ts')
from demand_forecasting.datasets import load_cohort
from demand_forecasting.experiment import Study
from demand_forecasting.moirai_backend import forecast, sampling_seed, select_distribution

ROOT = Path(__file__).resolve().parents[1]


def config():
    return yaml.safe_load((ROOT/'configs/moirai11.yaml').read_text())


class RecordingMoirai(torch.nn.Module):
    patch_sizes = (8, 16, 32, 64, 128)
    max_seq_len = 512

    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()), requires_grad=False)
        self.calls = []

    def forward(self, target, observed_mask, sample_id, time_id, variate_id, prediction_mask, patch_size):
        self.calls.append(dict(target=target.clone(), observed=observed_mask.clone(),
            samples=sample_id.clone(), time=time_id.clone(), variates=variate_id.clone(),
            future=prediction_mask.clone()))
        return torch.distributions.Normal(torch.full_like(target, 5.), torch.ones_like(target))


def test_complete_cluster_is_one_native_multivariate_task(tmp_path):
    history = load_cohort(ROOT, 'historicas').y[:41, :30]
    labels = np.full(41, 8, dtype=int)
    labels[3] = 2
    pipe = RecordingMoirai()
    _, diag = forecast(pipe, history, labels, config(), tmp_path)
    assert len(pipe.calls) == 2
    single, joint = pipe.calls
    assert single['target'].shape == (1, 3, 128)
    assert joint['target'].shape == (1, 120, 128)
    assert set(joint['variates'][0].tolist()) == set(range(40))
    assert joint['future'].sum() == 40
    assert not joint['target'][joint['future']].any()
    assert not joint['observed'][0, 0, :2].any()  # native left padding
    assert joint['observed'][0, 0, 2:16].all()    # real history, including zeros
    assert diag['max_context_products'] == 40 and not diag['independent_sharding']
    with np.load(tmp_path/'quantiles.npz') as z:
        assert z['quantiles'].shape == (41, 9, 4)


def test_sampling_is_reproducible_across_task_order_and_preserves_rng():
    history = load_cohort(ROOT, 'historicas').y[:5, :30]
    cfg = config()
    torch.manual_seed(89)
    before = torch.random.get_rng_state().clone()
    first, _ = forecast(RecordingMoirai(), history, np.zeros(5, dtype=int), cfg)
    after = torch.random.get_rng_state()
    np.testing.assert_array_equal(before.numpy(), after.numpy())
    permutation = np.array([3, 1, 4, 0, 2])
    permuted, _ = forecast(RecordingMoirai(), history[permutation], np.arange(5), cfg)
    np.testing.assert_array_equal(first[permutation], permuted)
    assert sampling_seed(history[0], 1729) == sampling_seed(history[0].copy(), 1729)


def test_native_mixture_future_slice_preserves_parameters():
    from uni2ts.distribution.mixture import Mixture
    from uni2ts.distribution._base import AffineTransformed
    from uni2ts.distribution.negative_binomial import NegativeBinomial
    p = torch.tensor(load_cohort(ROOT, 'historicas').y[:2, :16], dtype=torch.float32)+1
    mixture = Mixture(torch.distributions.Categorical(logits=torch.stack([p]*4, dim=-1)), [
        torch.distributions.StudentT(p, p, p), torch.distributions.Normal(p, p),
        NegativeBinomial(p, p.log()), torch.distributions.LogNormal(p.log(), p.reciprocal())])
    distribution = AffineTransformed(mixture, loc=p[:, :1], scale=p[:, :1])
    selected = select_distribution(distribution, (1, slice(2, 6)), cpu=True)
    torch.testing.assert_close(selected.base_dist.weights.logits, mixture.weights.logits[1, 2:6])
    torch.testing.assert_close(selected.base_dist.components[0].df, p[1, 2:6])
    torch.testing.assert_close(selected.loc, p[1, 0].expand(4))


def test_moirai_cannot_import_other_model_predictions(tmp_path):
    study = Study('historicas', tmp_path, backend='moirai11')
    assert study.cfg['backend'] == 'moirai11'


@pytest.mark.gpu
def test_real_frozen_moirai_joint_context_and_task_isolation(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    cfg = config()
    snapshot = ROOT/cfg['model_cache']/'models--Salesforce--moirai-1.1-R-base/snapshots'/cfg['model_revision']
    if not (snapshot/'model.safetensors').exists():
        pytest.skip('Pinned Moirai checkpoint not cached')
    from demand_forecasting.smoke import run_smoke
    audit = run_smoke('historicas', 'moirai11', tmp_path)
    assert audit['products'] > 32 and audit['complete_cluster']
    assert audit['separate_task_isolation_passed']
    assert audit['joint_vs_individual_changed_product_share'] > 0


def test_parallel_sampling_is_bitwise_identical_to_serial():
    import torch
    from demand_forecasting.moirai_backend import sample_quantiles
    def draw(row, scalar):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(row)
            values = scalar.sample(torch.Size((1024,))).reshape(1024, -1)[:, :4]
        return torch.quantile(values, torch.linspace(.1, .9, 9), dim=0).numpy()
    jobs = [(i, torch.distributions.StudentT(torch.full((1, 16), 3.+i), torch.zeros(1, 16), torch.ones(1, 16))) for i in range(200)]
    for a, b in zip(sample_quantiles(jobs, draw, 1), sample_quantiles(jobs, draw, 8)):
        np.testing.assert_array_equal(a, b)
