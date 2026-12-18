"""Pinned TimesFM 3 adapter preserving complete multivariate attention groups."""
from importlib import metadata
import json
from pathlib import Path
import time

import numpy as np

from .io import validate_prediction
from .metrics import q50


def load_pipeline(cfg, device=None):
    import torch
    from huggingface_hub import snapshot_download
    from timesfm3 import ModelConfig, TimesFM3Forecaster

    selected = device or cfg["device"]
    if selected.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; TimesFM 3 does not silently fall back to CPU")
    if cfg["dtype"] != "float32":
        raise ValueError("The validated TimesFM 3 backend requires float32")
    dist = metadata.distribution("timesfm")
    direct_url = json.loads(dist.read_text("direct_url.json") or "{}")
    installed_revision = direct_url.get("vcs_info", {}).get("commit_id")
    if installed_revision != cfg["source_revision"]:
        raise RuntimeError("Install the pinned TimesFM source using the project's timesfm3 extra")
    path = snapshot_download(
        cfg["model_id"], revision=cfg["model_revision"], cache_dir=cfg["model_cache"],
        allow_patterns=["config.json", "model.safetensors", "README.md", "LICENSE"],
    )
    # Evaluator automatically splits inputs above 32 variates. The base class
    # preserves the complete cluster; its batch dimension separates tasks.
    pipe = TimesFM3Forecaster(ModelConfig(
        checkpoint_path=path, device=selected,
        per_core_batch_size=cfg["individual_batch_size"],
        use_sdpa=True, local_files_only=True,
    ))
    if not pipe.config.use_variate_attention:
        raise RuntimeError("The checkpoint has cross-variate attention disabled")
    pipe.model.to(device=selected, dtype=torch.float32).eval()
    for parameter in pipe.model.parameters():
        parameter.requires_grad_(False)
    return pipe, path


def forecast(pipe, history, groups, cfg, out=None, progress=None):
    import torch

    history = np.asarray(history, dtype=np.float32)
    groups = np.asarray(groups)
    if (history.ndim != 2 or history.shape[0] == 0 or history.shape[1] == 0 or
            groups.shape != (len(history),) or groups.dtype.kind not in "iu" or
            np.any(groups < 0) or not np.isfinite(history).all()):
        raise ValueError("Expected finite [products, history] and nonnegative integer groups")
    if history.shape[1] > pipe.global_context:
        raise ValueError("History exceeds the native context; implicit truncation is prohibited")
    levels = np.asarray(pipe.config.quantiles, dtype=float)
    # Validate the point rule before doing any expensive forward pass.
    q50(np.zeros((1, len(levels), 1)), levels)
    quantiles = np.empty((len(history), len(levels), cfg["horizon"]), dtype=np.float32)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    singletons = [idx for idx in members if len(idx) == 1]
    joint = [idx for idx in members if len(idx) > 1]
    seen = np.zeros(len(history), dtype=np.uint8)
    calls = 0
    start = time.monotonic()
    options = dict(
        horizon=cfg["horizon"], return_quantiles=True,
        use_symmetric_averaging=cfg["use_symmetric_averaging"],
        make_positive=False, sort_quantiles=cfg["sort_quantiles"],
        use_znorm=False, padding_mode="none",
    )

    def assign(idx, output):
        q = np.asarray(output.quantiles, dtype=np.float32)
        if q.ndim == 2 and len(idx) == 1:
            q = q[None]
        expected = (len(idx), cfg["horizon"], len(levels))
        if q.shape != expected or not np.isfinite(q).all():
            raise RuntimeError(f"Invalid TimesFM quantile output: {q.shape}; expected {expected}")
        quantiles[idx] = q.transpose(0, 2, 1)
        seen[idx] += 1

    with torch.inference_mode():
        for offset in range(0, len(singletons), cfg["individual_batch_size"]):
            batch = singletons[offset:offset + cfg["individual_batch_size"]]
            outputs = list(pipe.predict_batch([history[idx[0]] for idx in batch], **options))
            if len(outputs) != len(batch):
                raise RuntimeError("TimesFM returned an unexpected number of independent tasks")
            for idx, result in zip(batch, outputs):
                assign(idx, result)
            calls += 1
        for j, idx in enumerate(joint):
            # One two-dimensional target, not a list of univariate targets.
            outputs = list(pipe.predict_batch([history[idx]], **options))
            if len(outputs) != 1:
                raise RuntimeError("TimesFM split a joint cluster unexpectedly")
            assign(idx, outputs[0])
            calls += 1
            if progress is not None and (j % 25 == 0 or j == len(joint)-1):
                progress(f"TimesFM joint groups {j+1}/{len(joint)}, members={len(idx)}")
    if not (seen == 1).all():
        raise RuntimeError("Forecasts do not cover each product exactly once")
    point = validate_prediction(q50(quantiles, levels), len(history), cfg["horizon"])
    if out is not None:
        np.savez_compressed(Path(out)/"quantiles.npz", quantiles=quantiles, levels=levels)
    return point, dict(
        backend="timesfm3", groups=len(members), max_context_products=max(map(len, members)),
        context_products_mean=float(np.mean([len(idx) for idx in members])),
        covered_skus=int(seen.sum()), calls=calls, seconds=time.monotonic()-start,
        independent_sharding=False, native_variate_attention=True,
        quantile_crossing_fraction=float((np.diff(quantiles, axis=1) < 0).mean()),
    )
