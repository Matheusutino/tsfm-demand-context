"""Shared dispatch for frozen foundation-model adapters."""
from importlib import import_module

BACKEND_MODULES = {
    "chronos2": "chronos_backend",
    "timesfm3": "timesfm_backend",
    "toto313m": "toto_backend",
    "moirai11": "moirai_backend",
}


def adapter(cfg):
    backend = cfg.get("backend", "chronos2")
    if backend not in BACKEND_MODULES:
        raise ValueError(f"Unknown forecasting backend: {backend}")
    return import_module(f".{BACKEND_MODULES[backend]}", __package__)


def load_pipeline(cfg, device=None):
    return adapter(cfg).load_pipeline(cfg, device)


def forecast(pipe, history, groups, cfg, out=None, progress=None):
    return adapter(cfg).forecast(pipe, history, groups, cfg, out, progress)
