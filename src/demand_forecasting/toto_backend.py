"""Frozen Toto 2.0-313M with complete multivariate cluster contexts."""
from importlib import metadata
import json
from pathlib import Path
import time

import numpy as np

from .io import validate_prediction
from .metrics import q50


def load_pipeline(cfg, device=None):
    import os
    # Large complete clusters fragment the CUDA cache; must precede the first allocation.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from huggingface_hub import snapshot_download
    try:
        from toto2 import Toto2Model
    except ImportError as exc:
        raise ImportError("Use the isolated Toto environment described in docs/TOTO313M.md") from exc

    selected = device or cfg["device"]
    if selected.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no automatic Toto CPU fallback")
    if cfg["dtype"] != "float32":
        raise ValueError("The validated Toto backend requires float32")
    for package in ("toto-2", "dd-unit-scaling"):
        direct = json.loads(metadata.distribution(package).read_text("direct_url.json") or "{}")
        if direct.get("vcs_info", {}).get("commit_id") != cfg["source_revision"]:
            raise RuntimeError(f"Install the pinned {package} source from requirements/toto313m.lock")
    path = snapshot_download(
        cfg["model_id"], revision=cfg["model_revision"], cache_dir=cfg["model_cache"],
        allow_patterns=["config.json", "*.safetensors", "README.md", "LICENSE"],
    )
    model = Toto2Model.from_pretrained(path).to(device=selected, dtype=torch.float32).eval()
    if model.config.num_variate_layers_per_group < 1:
        raise RuntimeError("The checkpoint does not contain cross-variate attention")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    from .toto_attention import install_shared_group_variate_attention
    install_shared_group_variate_attention(model)   # exact: skips the all-zero variate mask
    return model, path


def forecast(pipe, history, groups, cfg, out=None, progress=None):
    import torch
    import torch.nn.functional as F

    history = np.asarray(history, dtype=np.float32)
    groups = np.asarray(groups)
    if (history.ndim != 2 or min(history.shape) == 0 or groups.shape != (len(history),)
            or groups.dtype.kind not in "iu" or np.any(groups < 0) or not np.isfinite(history).all()):
        raise ValueError("Expected finite [products, history] and nonnegative integer groups")
    batch_size = cfg["individual_batch_size"]
    if batch_size < 1:
        raise ValueError("individual_batch_size must be positive")
    levels = np.asarray(pipe.output_head.knots, dtype=float)
    q50(np.zeros((1, len(levels), 1)), levels)
    patch = pipe.config.patch_size
    left_pad = (-history.shape[1]) % patch
    device = next(pipe.parameters()).device
    quantiles = np.empty((len(history), len(levels), cfg["horizon"]), dtype=np.float32)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    singletons = [idx for idx in members if len(idx) == 1]
    joint = [idx for idx in members if len(idx) > 1]
    seen = np.zeros(len(history), dtype=np.uint8)
    start, calls = time.monotonic(), 0

    def infer(idx, independent):
        nonlocal calls
        observed = torch.as_tensor(history[idx], dtype=torch.float32, device=device)
        target = observed[:, None, :] if independent else observed[None, :, :]
        mask = torch.ones_like(target, dtype=torch.bool)
        if left_pad:
            target = F.pad(target, (left_pad, 0), value=0.0)
            mask = F.pad(mask, (left_pad, 0), value=False)
        # Equal IDs mean related variates. Independent singleton tasks occupy
        # separate BATCH entries, never the variate axis of a shared task.
        ids = torch.zeros(target.shape[:-1], dtype=torch.long, device=device)
        q = pipe.forecast(
            {"target": target, "target_mask": mask, "series_ids": ids},
            horizon=cfg["horizon"], decode_block_size=cfg["decode_block_size"],
            has_missing_values=bool(left_pad),
            scaler_fallback_min_obs=cfg["scaler_fallback_min_obs"],
            quantile_real_cap_k=cfg["quantile_real_cap_k"],
        )
        expected = (len(levels), len(idx) if independent else 1, 1 if independent else len(idx), cfg["horizon"])
        if tuple(q.shape) != expected or not torch.isfinite(q).all():
            raise RuntimeError(f"Invalid Toto quantile output: {tuple(q.shape)}; expected {expected}")
        q = q[:, :, 0, :] if independent else q[:, 0, :, :]
        quantiles[idx] = q.permute(1, 0, 2).float().cpu().numpy()
        seen[idx] += 1
        calls += 1

    with torch.inference_mode():
        for offset in range(0, len(singletons), batch_size):
            infer(np.concatenate(singletons[offset:offset + batch_size]), independent=True)
        for j, idx in enumerate(joint):
            infer(idx, independent=False)
            if progress is not None and (j % 25 == 0 or j == len(joint)-1):
                progress(f"Toto joint groups {j+1}/{len(joint)}, members={len(idx)}")
    if not (seen == 1).all():
        raise RuntimeError("Toto must forecast every product exactly once")
    point = validate_prediction(q50(quantiles, levels), len(history), cfg["horizon"])
    if out is not None:
        np.savez_compressed(Path(out)/"quantiles.npz", quantiles=quantiles, levels=levels)
    return point, dict(
        backend="toto313m", groups=len(members), max_context_products=max(map(len, members)),
        context_products_mean=float(np.mean([len(idx) for idx in members])), covered_skus=int(seen.sum()),
        calls=calls, seconds=time.monotonic()-start, independent_sharding=False,
        native_variate_attention=True, observed_history_length=history.shape[1],
        left_padding=left_pad, native_final_patch_mask_policy=True,
        quantile_crossing_fraction=float((np.diff(quantiles, axis=1) < 0).mean()),
    )
