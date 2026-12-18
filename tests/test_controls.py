"""Controls on real cohorts: matched sizes, temporal isolation and resource failures."""
import json
from pathlib import Path

import numpy as np
import pytest

from demand_forecasting.controls import (classical_forecast, control_features,
    matched_random_labels)
from demand_forecasting.controlled_study import Study
from demand_forecasting.datasets import load_cohort
from demand_forecasting.experiment import select_global_strategy, ROOT, SEEDS
from demand_forecasting.weights import fit_gate


def native_reference():
    folder = ROOT/'results/runs/v10/main/chronos2/historicas'
    if not (folder/'forecasts/softdtw-all/4/11/30/q50.npy').exists():
        pytest.skip('Real v10 forecast references are not available locally')
    return folder


def test_random_groups_preserve_actual_partition_capacities_and_seed():
    folder = native_reference()
    labels = np.load(folder/'groups/30/softdtw_k4_11_all.npy')
    clustered = labels < 4  # the other products are singletons
    first = matched_random_labels(labels,30,11,4,clustered)
    np.testing.assert_array_equal(np.bincount(first),np.bincount(labels))
    np.testing.assert_array_equal(first[~clustered],labels[~clustered])
    np.testing.assert_array_equal(first,matched_random_labels(labels,30,11,4,clustered))
    assert not np.array_equal(first,labels)
    assert not np.array_equal(first,matched_random_labels(labels,30,29,4,clustered))


def test_volume_only_and_fixed_decay_are_past_only_with_unknown_observations():
    y = load_cohort(ROOT,'food_demand').y
    volume,tau = control_features(y,125,'volume')
    np.testing.assert_allclose(volume[:,0],np.log1p(np.nanmean(y[:,:125],axis=1)))
    assert volume.shape == (len(y),1) and np.isnan(tau).all()
    features,decays = control_features(y,125,'fixed_decay',16.)
    assert np.unique(decays).tolist() == [16.]
    changed = y.copy();changed[:,125:] = 1e8
    np.testing.assert_array_equal(features,control_features(changed,125,'fixed_decay',16.)[0])
    np.testing.assert_array_equal(volume,control_features(changed,125,'volume')[0])
    assert np.isfinite(features).all()


def test_classical_forecasts_use_only_real_past_values_and_declared_season():
    y = load_cohort(ROOT,'historicas').y
    past = y[:,:30]
    seasonal = classical_forecast(past,'seasonal_naive',4,12)
    np.testing.assert_array_equal(seasonal,y[:,18:22])
    with pytest.raises(ValueError,match='Insufficient'):
        classical_forecast(past[:,:5],'seasonal_naive',4,12)


def test_gate_supports_four_features_and_volume_only():
    folder = native_reference();y = np.load(ROOT/'data/processed/v10/historicas/panel.npy')  # cohort of the stored forecasts
    blocks = []
    eligible = (y[:,:30] > 0).any(axis=1)  # same rows in every block
    for c in [30,34]:
        individual = np.load(folder/f'forecasts/individual/0/0/{c}/q50.npy')
        ensemble = np.mean([np.load(folder/f'forecasts/softdtw-all/4/{seed}/{c}/q50.npy') for seed in SEEDS[:3]],axis=0)
        features,_ = control_features(y,c,'activity',1.)
        blocks.append((features[eligible],individual[eligible],ensemble[eligible],y[eligible,c:c+4]))
    assert len(fit_gate(blocks,.001)['beta']) == 5
    one = [(x[:,3:4],p,q,a) for x,p,q,a in blocks]
    fitted = fit_gate(one,.001)
    assert len(fitted['beta']) == 2 and fitted['feature_count'] == 1


def replay(study, c, k=1):
    """Deterministic past-only stand-in for a forecast."""
    return np.repeat(study.history(c)[:,-3*k:].mean(axis=1,keepdims=True),4,axis=1)


def test_control_selection_ignores_test_targets(tmp_path):
    study = Study('historicas',tmp_path)
    study.base_control = lambda c,budget,kind: (replay(study,c),replay(study,c,2))
    (tmp_path/'3').mkdir()
    first = study.fit_control(3,'volume','temporal',[1.])
    study.y = study.y.copy();study.y[:,study.cuts['test'][0]:] = 1e8;study.histories = {}
    second = study.fit_control(3,'volume','temporal',[1.])
    assert first['penalty'] == second['penalty']
    np.testing.assert_array_equal(first['fit']['beta'],second['fit']['beta'])
    assert not first['test_targets_used_for_selection']
    assert first['train_origins']==[26,28] and first['selection_origins']==[32,34] and first['refit_origins']==[26,28,30,32,34]


def test_global_resource_failure_is_recorded_without_a_metric(tmp_path):
    study = Study('historicas',tmp_path)
    def unavailable(*args,**kwargs):
        raise MemoryError('actual allocation failure fixture')
    study.forecast = unavailable
    study.prepare_global()
    marker = json.loads((tmp_path/'global_context.json').read_text())
    assert not marker['available'] and marker['no_subsampling']
    assert not (tmp_path/'summary.csv').exists()
    assert len(marker['attempts']) == 1


def test_global_does_not_hide_programming_errors(tmp_path):
    study = Study('historicas',tmp_path)
    def broken(*args,**kwargs):
        raise ValueError('invalid cluster labels')
    study.forecast = broken
    with pytest.raises(ValueError,match='invalid cluster'):
        study.prepare_global()
    assert not (tmp_path/'global_context.json').exists()


def test_end_to_end_replay_runs_both_phases_and_excludes_global(tmp_path):
    """Replay is an orchestration fixture, not an accuracy study."""
    class Replay(Study):
        def select_k(self):
            return 8
        def group_stability(self):
            pass  # needs the CUDA distance matrix
        def group_sizes(self, c):
            return []  # needs the CUDA distance matrix
        def forecast(self,method,c,seed=0,k=0):
            if method in ('seasonal_naive','moving_median'):
                return self.classical(method,c)
            if method == 'global_context':
                raise MemoryError('Global resource failure fixture')
            return replay(self,c,1 if method=='individual' else 1+seed%3)
    root = tmp_path/'chronos2'/'historicas'
    study = Replay('historicas',root)
    study.run('validation')
    select_global_strategy(tmp_path,[('chronos2','historicas')])
    study.run('test')
    import pandas as pd
    scores = pd.read_csv(root/'summary.csv')
    assert len(scores) == 120  # 15 available methods x 2 splits x 4 ensemble sizes
    assert 'global_context' not in set(scores.method) and np.isfinite(scores.sku_mae).all()
    protocol = json.loads((root/'protocol.json').read_text())
    assert len(protocol['methods']) == 16 and protocol['version']==10
    individual = scores[(scores.method=='individual')&(scores.split=='test')&(scores.budget==10)].sku_mae.iloc[0]
    from demand_forecasting.weights import mae_per_sku
    expected = mae_per_sku(np.hstack([replay(study,c) for c in study.cuts['test']]),study.targets(study.cuts['test']))
    assert individual == pytest.approx(np.nanmean(expected))
    for budget in [1,3,5,10]:
        marker = json.loads((root/str(budget)/'evaluation_complete.json').read_text())
        assert len(marker['evaluated_methods']) == 15
        selection = json.loads((root/str(budget)/'selection.json').read_text())
        assert selection['controls']['volume']['fit']['feature_count']==1
        assert selection['max_calibration_target_index'] < study.cuts['test'][0]
    study.run('test')  # a completed study resumes from its caches


def test_moving_median_uses_past_window_chosen_on_validation_only(tmp_path):
    history = np.array([[9., 1., 2., 3., 100.]])
    np.testing.assert_array_equal(classical_forecast(history,'moving_median',4,12,4),[[2.5]*4])
    with pytest.raises(ValueError,match='moving-median'):
        classical_forecast(history,'moving_median',4,12,8)
    study = Study('historicas',tmp_path)
    window = study.median_window()
    study.y = study.y.copy();study.y[:,study.cuts['test'][0]:] = 1e8;study.histories = {}
    assert study.median_window() == window
