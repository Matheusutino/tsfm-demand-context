"""Protocol-v10 cohorts: one membership rule and the rolling origins of every dataset.

A cohort holds the products with positive demand before the first test origin. Within the
cohort, a product is eligible at an origin only after its first positive demand
(`Study.eligible`), so no origin uses the future. The original processed cohorts in
data/processed/<name> are read but never changed.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .datasets import STEP, monthly_panel, read_sales, split_ranges
from .io import atomic_json, atomic_npy, sha


def rolling(first, count):
    """`count` validation and `count` test origins; the test starts where the validation targets end."""
    validation = [first+STEP*i for i in range(count)]
    return dict(validation=validation, test=[validation[-1]+4+STEP*i for i in range(count)])


ORIGINS = dict(online_retail=rolling(60, 10), dominicks=rolling(60, 10), food_demand=rolling(101, 10),
               historicas=rolling(26, 5), uci_weekly=rolling(28, 5))


def prepare_cohort(root, name):
    root = Path(root)
    base, out = root/'data/processed'/name, root/'data/processed/v10'/name
    if name == 'food_demand':
        from .food import prepare_food
        prepare_food(root)
    elif name == 'uci_weekly':
        from .uci_weekly import prepare_uci_weekly
        prepare_uci_weekly(root)
    parent = json.loads((base/'manifest.json').read_text())
    for filename, expected in parent['sha256'].items():
        if sha(base/filename) != expected:
            raise ValueError(f'Processed data changed: {base/filename}')
    cutoffs = ORIGINS[name]
    first_test = cutoffs['test'][0]
    sources = {'parent_manifest': sha(base/'manifest.json')}
    if name == 'historicas':           # products first sold between the old and the new limit exist only in the source
        raw = root/'data/raw/Vendas Historicas.xlsx'
        y, cohort, _, _ = monthly_panel(read_sales(raw)[0], before=first_test)
        sources['raw'] = sha(raw)
    elif name == 'uci_weekly':
        from .uci_weekly import make_panel, read_archive
        raw = root/'data/raw/uci_weekly/sales_transactions_dataset_weekly.zip'
        y, cohort, _ = make_panel(read_archive(raw.read_bytes()), before=first_test)
        sources['raw'] = sha(raw)
    else:                              # the original cohorts already contain every product sold before the limit
        y, cohort = np.load(base/'panel.npy'), pd.read_parquet(base/'cohort.parquet')
        assert parent['cutoffs']['validation'][0] >= first_test
    keep = (np.nan_to_num(y[:, :first_test]) > 0).any(axis=1)
    y, cohort = y[keep], cohort[keep].reset_index(drop=True)
    split_ranges(cutoffs, parent['horizon'], y.shape[1])
    if min(cutoffs['validation']) < parent['window']:
        raise ValueError('The first origin does not cover the grouping window')
    if (out/'manifest.json').exists():
        saved = json.loads((out/'manifest.json').read_text())
        if saved['sources'] != sources or saved['cutoffs'] != cutoffs or saved['cohort_skus'] != len(y):
            raise ValueError(f'The v10 cohort of {name} exists with different inputs')
        for filename, expected in saved['sha256'].items():
            if sha(out/filename) != expected:
                raise ValueError(f'Processed data changed: {out/filename}')
        return saved
    out.mkdir(parents=True, exist_ok=True)
    atomic_npy(out/'panel.npy', y)
    cohort.to_parquet(out/'cohort.parquet', index=False)
    (out/'calendar.csv').write_bytes((base/'calendar.csv').read_bytes())
    files = ['panel.npy', 'cohort.parquet', 'calendar.csv']
    if parent.get('observation_mask'):
        atomic_npy(out/'observed_mask.npy', np.isfinite(y))
        files.append('observed_mask.npy')
    kept = ('dataset', 'frequency', 'horizon', 'window', 'bin_size', 'season_length', 'observation_mask',
            'missing_policy', 'history_imputation', 'source')
    manifest = dict({k: parent[k] for k in kept if k in parent}, cutoffs=cutoffs, cohort_skus=len(y),
        cohort_rule=f'positive demand before the first test origin {first_test}; eligible at an origin only after the first positive demand',
        sources=sources, sha256={f: sha(out/f) for f in files})
    atomic_json(out/'manifest.json', manifest)
    return manifest
