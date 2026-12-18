"""Explicit per-backbone configuration loading."""
from pathlib import Path

import yaml

from .model import BACKEND_MODULES


def load_model_config(root, backend):
    if backend not in BACKEND_MODULES:
        raise ValueError(f"Unknown forecasting backend: {backend}")
    path = Path(root)/'configs'/f'{backend}.yaml'
    config = yaml.safe_load(path.read_text())
    if config.get('backend') != backend:
        raise ValueError(f'Configuration backend disagrees with filename: {path}')
    for key in ('model_id', 'model_revision', 'device', 'dtype', 'horizon', 'point_rule', 'softdtw', 'kmedoids'):
        if key not in config:
            raise ValueError(f'Missing configuration key {key}: {path}')
    if config['point_rule'] != 'q50' or config['horizon'] != 4:
        raise ValueError('The frozen evaluation protocol requires q50 and a four-period horizon')
    return config
