"""Split boundaries and forecast validation."""
import numpy as np
import pytest
from demand_forecasting.datasets import load_cohort,split_ranges
from demand_forecasting.experiment import ABLATION_DATASETS,ROOT,STRATEGIES,TREATMENTS,select_global_strategy
from demand_forecasting.clustering import cluster,distance_matrix,separate_groups,isolate_inactive
from demand_forecasting.controls import matched_random_labels
from demand_forecasting.io import validate_prediction


def test_inactive_products_are_alone_in_both_arms():
    active=np.array([True,False,True,True,False,True]);labels=isolate_inactive(np.array([0,1,1,0]),active)
    random=matched_random_labels(labels,92,11,2,active)
    for g in (labels,random):
        assert len(set(g[~active]))==2 and not set(g[~active])&set(g[active])
    assert np.array_equal(np.bincount(random),np.bincount(labels))
    assert np.array_equal(random[~active],labels[~active])


def test_clustering_is_deterministic_per_seed_and_uses_every_product():
    x=np.random.default_rng(0).normal(size=(60,3))+np.repeat([[0.],[20.],[40.]],20,axis=0)
    d=np.abs(x[:,None]-x[None]).sum(axis=2)
    g=cluster(d,3,11,5,100)
    assert np.array_equal(g,cluster(d,3,11,5,100)) and sorted(np.bincount(g))==[20,20,20]


@pytest.mark.gpu
def test_distance_matrix_is_symmetric_with_zero_diagonal():
    torch=pytest.importorskip('torch')
    if not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    d=distance_matrix(np.random.default_rng(0).normal(size=(20,8)),.1)
    assert np.array_equal(d,d.T) and not np.diag(d).any() and (d[np.triu_indices(20,1)]>0).all()


@pytest.mark.parametrize('p',[np.zeros((2,3)),np.full((2,4),np.nan),np.full((2,4),-1)])
def test_invalid_prediction_is_rejected(p):
    with pytest.raises(ValueError):validate_prediction(p,2)


@pytest.mark.parametrize('name',['online_retail','dominicks','historicas','food_demand','uci_weekly'])
def test_train_validation_test_are_contiguous_and_test_history_contains_validation(name):
    if not (ROOT/'data/processed/v10'/name/'manifest.json').exists():
        pytest.skip('Processed cohort is not available locally')
    data=load_cohort(ROOT,name);s=data.split
    assert s['train'][0]==0 and s['train'][1]==s['validation'][0] and s['validation'][1]==s['test'][0]
    assert s['test'][1]<=data.y.shape[1]
    assert data.manifest['cutoffs']['test'][0]==s['validation'][1]  # first test context = train + validation


@pytest.mark.parametrize('cuts',[dict(validation=[10,12],test=[18]),dict(validation=[10],test=[12]),dict(validation=[10],test=[18])])
def test_overlapping_or_gapped_splits_are_rejected(cuts):
    with pytest.raises(ValueError,match='consecutive'):
        split_ranges(cuts,4,30)


def test_k_candidates_follow_one_rule(tmp_path):
    from demand_forecasting.experiment import Study
    assert Study('historicas',tmp_path).ks==[4,8,16,32,64,128]


class FakeModel:
    """Stands in for the GPU call: the forecast is the mean of the group's last value."""
    def __call__(self, study, method, c, seed=0, k=0, rows=None):
        rows = study.eligible(c) if rows is None else rows
        groups = study.groups_for(method, c, seed, k)
        out = np.repeat(study.history(c)[:, -1:], 4, axis=1).astype(float)
        if method == 'individual':
            out[~rows] = 0
            return out
        out = study.forecast('individual', c).copy()
        for g in np.unique(groups[rows]):
            m = rows & (groups == g)
            out[m] = study.history(c)[m].mean()
        return out


@pytest.fixture
def strategies(tmp_path, monkeypatch):
    from demand_forecasting.controlled_study import Study
    monkeypatch.setattr(Study, 'compute', lambda self, *a, **kw: FakeModel()(self, *a, **kw))
    study = Study('historicas', tmp_path)
    def labels(c, seed, k):
        members = study.members(c)
        return isolate_inactive(np.random.default_rng(seed).integers(0, k, members.sum()), members)
    monkeypatch.setattr(study, 'labels', labels)
    study.k = 4
    return study


def test_each_strategy_shares_clustered_forecasts_with_its_counterpart(strategies):
    study, c = strategies, strategies.cuts['validation'][0]
    category = study.category(c)
    left = dict(inactive=category == 2, intermittent=(category == 1) | (category == 2))
    assert left['inactive'].any() and (category == 1).any() and (category == 0).any()
    individual = study.forecast('individual', c)
    for method in ('softdtw', 'random_context'):
        p = {}
        for s in STRATEGIES:
            study.strategy = s
            p[s] = study.forecast(method, c, 11, 4)
        for kind, mask in left.items():
            np.testing.assert_array_equal(p[f'{kind}_individual'][~mask], p[f'{kind}_separate'][~mask])
            np.testing.assert_array_equal(p[f'{kind}_individual'][mask], individual[mask])
            assert not np.array_equal(p[f'{kind}_separate'][mask], individual[mask])
    assert study.scope == 'active'


def test_separate_groups_do_not_depend_on_the_arm(strategies):
    study, c = strategies, strategies.cuts['validation'][0]
    for kind, code in (('inactive', (2,)), ('intermittent', (1, 2))):
        study.strategy, mask = f'{kind}_separate', np.isin(study.category(c), code)
        np.testing.assert_array_equal(study.forecast('softdtw', c, 11, 4)[mask], study.forecast('random_context', c, 11, 4)[mask])


def test_adi_categories_follow_the_definition(strategies):
    study, c = strategies, strategies.cuts['validation'][0]
    w = study.window
    study.y = study.y.copy()
    study.y[:6, 0] = 1.          # sold before the window, so eligible
    study.y[:6, c-w:c] = 1.
    study.y[1, c-w:c-w+2] = 0.   # 12/10 = 1.20
    study.y[2, c-w:c-w+3] = 0.   # 12/9 = 1.33
    study.y[3, c-w:c] = 0.
    study.y[4, c-w:c] = np.nan
    study.y[5, c-w:c-w+6] = np.nan   # 6 observed, 6 positive
    assert study.category(c)[:6].tolist() == [0, 0, 1, 2, -1, 0]


def test_food_demand_strategies_coincide():
    from demand_forecasting.experiment import Study
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        study = Study('food_demand', folder)
        c = study.cuts['validation'][0]
        assert (study.category(c) == -1).any() and not np.isin(study.category(c), (1, 2)).any()
        assert {study.scope_for(s, c) for s in STRATEGIES} == {'active'}


def test_inactivity_is_decided_per_origin_from_the_past_only(strategies):
    study, c = strategies, strategies.cuts['validation'][0]
    before = study.inactive(c)
    study.y = study.y.copy(); study.y[:, c:] = 1e8
    np.testing.assert_array_equal(before, study.inactive(c))


def test_separate_groups_are_balanced_bounded_and_identical_across_arms():
    g = separate_groups(359, 916, 8, 11, 84)
    size = np.bincount(g)
    assert len(g) == 359 and size.max() <= int(np.ceil(916/8)) and size.max()-size.min() <= 1
    np.testing.assert_array_equal(g, separate_groups(359, 916, 8, 11, 84))


def test_validation_ignores_test_and_ablation_covers_fixed_populations(strategies):
    study = strategies
    import pandas as pd
    first = study.validate_strategies()
    (study.root/'strategy_validation.json').unlink()
    original = study.y
    study.y = study.y.copy(); study.y[:, study.cuts['test'][0]:] = 1e8
    study.histories = {}
    assert study.validate_strategies()['validation_mae'] == first['validation_mae']
    study.y, study.histories = original, {}
    study.strategy = 'inactive_separate'
    study.strategy_ablation(); study.adi_categories()
    assert study.strategy == 'inactive_separate'
    table = pd.read_csv(study.root/'strategy_ablation.csv')
    assert set(table.strategy) == {*STRATEGIES, 'individual'}
    assert (table.groupby(['split', 'population']).pairs.nunique() == 1).all()     # same population everywhere
    pairs = table[table.split == 'test'].drop_duplicates('population').set_index('population').pairs
    eligible = sum(int(study.eligible(c).sum()) for c in study.cuts['test'])
    assert pairs['regular']+pairs['intermittent']+pairs['inactive'] == pairs['all'] == eligible
    val = table[(table.split == 'validation') & (table.arm == 'softdtw') & (table.population == 'all')].set_index('strategy')
    assert np.isfinite(val.mae).all()
    sizes = pd.read_csv(study.root/'group_sizes.csv')
    assert set(sizes.strategy) == set(STRATEGIES)
    for (_, c), n in sizes.groupby(['strategy', 'cutoff']).products.sum().items():
        assert n == study.eligible(c).sum()
    counts = pd.read_csv(study.root/'adi_categories.csv')
    assert (counts[['regular', 'intermittent', 'inactive', 'undefined']].sum(axis=1) == counts.products).all()
    assert (counts.products+counts.not_sold_yet == len(study.y)).all()


def test_validation_phase_stops_before_test_and_test_phase_needs_the_frozen_selection(strategies, monkeypatch):
    study = strategies
    monkeypatch.setattr(study, 'prepare', lambda: None); monkeypatch.setattr(study, 'select_k', lambda: 4)
    seen, real = [], study.forecast
    monkeypatch.setattr(study, 'forecast', lambda m, c, *a, **kw: (seen.append(c), real(m, c, *a, **kw))[1])
    study.run('validation')
    assert set(seen) == set(study.cuts['validation']) and not (study.root/'strategy_selection.json').exists()
    with pytest.raises(FileNotFoundError):
        study.run('test', study.root/'missing.json')


def test_global_strategy_weighs_cells_equally_and_prefers_inactive_individual_on_ties(tmp_path):
    import json
    def write(dataset, individual, **mae):
        folder = tmp_path/'chronos2'/dataset; folder.mkdir(parents=True, exist_ok=True)
        (folder/'strategy_validation.json').write_text(json.dumps(dict(individual_mae=individual,
            validation_mae={s: mae.get(s, individual) for s in STRATEGIES})))
    cells = [('chronos2', d) for d in (*ABLATION_DATASETS, 'uci_weekly')]
    for d in ABLATION_DATASETS:
        write(d, 10.)
    assert select_global_strategy(tmp_path, cells) == 'inactive_individual'
    write('dominicks', 1000., all_grouped=999.)
    with pytest.raises(ValueError, match='Frozen'):
        select_global_strategy(tmp_path, cells)
    (tmp_path/'strategy_selection.json').unlink()
    write('historicas', 1., intermittent_separate=.9)          # larger relative gain than Dominick's
    assert select_global_strategy(tmp_path, cells) == 'intermittent_separate'
    (tmp_path/'chronos2/online_retail/strategy_validation.json').unlink()
    with pytest.raises(FileNotFoundError):
        select_global_strategy(tmp_path, cells)


def test_products_are_invisible_before_their_first_sale(strategies):
    study, c = strategies, strategies.cuts['validation'][0]
    new = np.flatnonzero(~study.eligible(c))
    assert len(new)                                            # the cohort rule looks at the first test origin
    assert np.isnan(study.target(c)[new]).all() and not study.features(c, 'activity', 1.)[0][new].any()
    for s in STRATEGIES:
        study.strategy = s
        assert not study.forecast('softdtw', c, 11, 4)[new].any()
        study.scope = study.scope_for(s, c)
        assert not study.members(c)[new].any() and not study.left_out(c)[new].any()
        study.scope = 'active'
    before = (study.category(c), study.features(c, 'activity', 1.)[0], study.forecast('softdtw', c, 11, 4))
    study.y = study.y.copy(); study.y[:, c:] = 1e8; study.histories = {}
    after = (study.category(c), study.features(c, 'activity', 1.)[0], study.forecast('softdtw', c, 11, 4))
    for a, b in zip(before, after):
        np.testing.assert_array_equal(a, b)
    assert study.eligible(c+4)[new].all()                      # eligible once sold


@pytest.mark.parametrize('name', ['online_retail', 'dominicks', 'historicas', 'food_demand', 'uci_weekly'])
def test_calibration_stages_share_no_target(name):
    from demand_forecasting.cohorts import ORIGINS
    from demand_forecasting.experiment import calibration_origins
    cuts = ORIGINS[name]
    fit, selection = calibration_origins(cuts['validation'])
    targets = lambda origins: {t for c in origins for t in range(c, c+4)}
    assert not targets(fit) & targets(selection) and not targets(cuts['validation']) & targets(cuts['test'])
    assert max(targets(fit)) < min(targets(selection)) and len(selection) >= 2


@pytest.mark.parametrize('name', ['online_retail', 'dominicks', 'historicas', 'food_demand', 'uci_weekly'])
def test_every_k_is_feasible_and_window_is_covered(name, tmp_path):
    from demand_forecasting.experiment import Study
    if not (ROOT/'data/processed/v10'/name/'manifest.json').exists():
        pytest.skip('Processed cohort is not available locally')
    study = Study(name, tmp_path)
    for c in (*study.cuts['validation'], *study.cuts['test']):
        assert c >= study.window
        for scope in ('all', 'active', 'regular'):
            study.scope = scope
            assert study.members(c).sum() >= max(study.ks)
