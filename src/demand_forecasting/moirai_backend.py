"""Moirai 1.1-R Base with full cluster context and reproducible native sampling."""
import hashlib
from importlib import metadata
import json
import multiprocessing
import os
from pathlib import Path
import time

import numpy as np

from .io import validate_prediction
from .metrics import q50


def load_pipeline(cfg, device=None):
    import torch
    from huggingface_hub import snapshot_download
    try:
        from uni2ts.model.moirai import MoiraiModule
    except ImportError as exc:
        raise ImportError('Use the isolated environment in docs/MOIRAI11.md') from exc
    selected = device or cfg['device']
    if not selected.startswith('cuda') or not torch.cuda.is_available():
        raise RuntimeError('The Moirai study requires CUDA; no CPU fallback')
    if cfg['dtype'] != 'float32':
        raise ValueError('The validated Moirai backend requires float32')
    direct = json.loads(metadata.distribution('uni2ts').read_text('direct_url.json') or '{}')
    if direct.get('vcs_info', {}).get('commit_id') != cfg['source_revision']:
        raise RuntimeError('Install the pinned Uni2TS source from requirements/moirai11.lock')
    path = snapshot_download(cfg['model_id'], revision=cfg['model_revision'], cache_dir=cfg['model_cache'],
        allow_patterns=['config.json', '*.safetensors', 'README.md', 'LICENSE*'])
    module = MoiraiModule.from_pretrained(path).to(device=selected, dtype=torch.float32).eval()
    if cfg['patch_size'] not in module.patch_sizes:
        raise ValueError('The fixed patch size is not supported by this checkpoint')
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    from .moirai_attention import install_blocked_packed_attention
    # Exact: segment-sum scaler, lazy packing mask, query-blocked attention (all keys kept).
    install_blocked_packed_attention(module, cfg.get('query_chunk', 256))
    return module, path


def select_distribution(distribution, index, cpu=False):
    """Slice native scalar distributions without changing their parameters.

    Only classes emitted by the pinned Moirai 1.1 mixture are supported. Moving
    the future-only distribution to CPU avoids sampling historical/padded tokens.
    """
    import torch
    d = distribution
    def take(value):
        result = torch.broadcast_to(torch.as_tensor(value), d.batch_shape)[index]
        return result.cpu() if cpu else result
    name = type(d).__name__
    if name == 'AffineTransformed':
        return type(d)(select_distribution(d.base_dist, index, cpu), loc=take(d.loc), scale=take(d.scale))
    if name == 'Mixture':
        logits = d.weights.logits[index]
        if cpu:
            logits = logits.cpu()
        return type(d)(torch.distributions.Categorical(logits=logits),
            [select_distribution(component, index, cpu) for component in d.components])
    if isinstance(d, torch.distributions.StudentT):
        return type(d)(take(d.df), take(d.loc), take(d.scale))
    if isinstance(d, (torch.distributions.Normal, torch.distributions.LogNormal)):
        return type(d)(take(d.loc), take(d.scale))
    if name == 'NegativeBinomial':
        return type(d)(total_count=take(d.total_count), logits=take(d.logits))
    raise TypeError(f'Unsupported native Moirai distribution: {name}')


def sampling_seed(history, base_seed):
    """Common per-history random numbers, independent of grouping and task order."""
    h = hashlib.blake2b(digest_size=8, person=b'moirai11')
    h.update(int(base_seed).to_bytes(8, 'little', signed=False))
    h.update(np.asarray(history, dtype='<f4').tobytes())
    return int.from_bytes(h.digest(), 'little') % (2**63-1)


_jobs, _draw = None, None  # inherited by forked sampling workers


def _quantiles(index):
    return _draw(*_jobs[index])


def sample_quantiles(jobs, draw, workers):
    """Run the independent, individually seeded draws; worker processes change nothing but the wall time."""
    global _jobs, _draw
    import torch
    if workers <= 1 or len(jobs) < 64:
        return [draw(*job) for job in jobs]
    _jobs, _draw = jobs, draw
    try:
        with multiprocessing.get_context('fork').Pool(workers, torch.set_num_threads, (1,)) as pool:
            return pool.map(_quantiles, range(len(jobs)), chunksize=max(1, len(jobs)//(8*workers)))
    finally:
        _jobs, _draw = None, None


def forecast(pipe, history, groups, cfg, out=None, progress=None):
    import torch
    from uni2ts.model.moirai import MoiraiForecast

    history = np.asarray(history, dtype=np.float32)
    groups = np.asarray(groups)
    if (history.ndim != 2 or min(history.shape) == 0 or groups.shape != (len(history),)
            or groups.dtype.kind not in 'iu' or np.any(groups < 0) or not np.isfinite(history).all()):
        raise ValueError('Expected finite [products, history] and nonnegative integer groups')
    patch, horizon = cfg['patch_size'], cfg['horizon']
    batch_size, samples = cfg['individual_batch_size'], cfg['num_samples']
    if patch not in pipe.patch_sizes or batch_size < 1 or samples < 2 or cfg['sampling_device'] != 'cpu':
        raise ValueError('Invalid Moirai patch, batch size or native sampling settings')
    context_tokens = (history.shape[1]+patch-1)//patch
    future_tokens = (horizon+patch-1)//patch
    if context_tokens+future_tokens > pipe.max_seq_len:
        raise ValueError('History exceeds native temporal positions; implicit truncation is forbidden')
    device = next(pipe.parameters()).device
    levels = np.arange(1, 10, dtype=float)/10
    quantiles = np.empty((len(history), len(levels), horizon), dtype=np.float32)
    seen = np.zeros(len(history), dtype=np.uint8)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    singletons = [idx for idx in members if len(idx) == 1]
    joint = [idx for idx in members if len(idx) > 1]
    start, calls, sampling_seconds, jobs = time.monotonic(), 0, 0., []

    def infer(idx, independent):
        nonlocal calls
        n = 1 if independent else len(idx)
        target = torch.as_tensor(history[idx], device=device)
        target = target[:, :, None] if independent else target.T[None]
        predictor = MoiraiForecast(prediction_length=horizon, context_length=history.shape[1],
            target_dim=n, feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0,
            module=pipe, patch_size=patch, num_samples=samples).eval()
        # Fixed patch size bypasses the upstream auto-patch validation/selection.
        distribution = predictor._get_distr(patch, target, torch.ones_like(target, dtype=torch.bool),
            torch.zeros(target.shape[:2], device=device, dtype=torch.bool))
        first = n*context_tokens
        future = select_distribution(distribution,
            (slice(None), slice(first, first+n*future_tokens), slice(0, patch)), cpu=True)
        for j, row in enumerate(idx):
            b, v = (j, 0) if independent else (0, j)
            scalar = select_distribution(future, (b, slice(v*future_tokens, (v+1)*future_tokens), slice(None)))
            jobs.append((int(row), scalar))
        seen[idx] += 1
        calls += 1

    def draw(row, scalar):
        # Native Student-t/normal/negative-binomial/log-normal mixture samples.
        # CPU RNG state is restored; unrelated CUDA tasks are untouched.
        with torch.inference_mode(), torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(sampling_seed(history[row], cfg['sampling_seed']))
            draws = scalar.sample(torch.Size((samples,))).reshape(samples, -1)[:, :horizon]
        if not torch.isfinite(draws).all():
            raise RuntimeError('Nonfinite native Moirai samples')
        return torch.quantile(draws, torch.as_tensor(levels, dtype=draws.dtype), dim=0).numpy()

    with torch.inference_mode():
        for offset in range(0, len(singletons), batch_size):
            infer(np.concatenate(singletons[offset:offset+batch_size]), independent=True)
        for j, idx in enumerate(joint):
            infer(idx, independent=False)
            if progress is not None and (j % 25 == 0 or j == len(joint)-1):
                progress(f'Moirai joint groups {j+1}/{len(joint)}, members={len(idx)}')
    sampling_start = time.monotonic()
    workers = min(16, os.cpu_count() or 1) if cfg.get('sampling_workers') is None else cfg['sampling_workers']
    for (row, _), values in zip(jobs, sample_quantiles(jobs, draw, workers)):
        quantiles[row] = values
    sampling_seconds = time.monotonic()-sampling_start
    if not (seen == 1).all():
        raise RuntimeError('Moirai must forecast every product exactly once')
    point = validate_prediction(q50(quantiles, levels), len(history), horizon)
    if out is not None:
        np.savez_compressed(Path(out)/'quantiles.npz', quantiles=quantiles, levels=levels)
    return point, dict(backend='moirai11', groups=len(members), max_context_products=max(map(len, members)),
        context_products_mean=float(np.mean([len(idx) for idx in members])), covered_skus=int(seen.sum()),
        calls=calls, seconds=time.monotonic()-start, independent_sharding=False, native_variate_attention=True,
        patch_size=patch, observed_history_length=history.shape[1], num_samples=samples,
        quantile_method='empirical native mixture samples; linear interpolation', sampling_device='cpu',
        sampling_seconds=sampling_seconds, rng_policy='fixed base seed plus per-product historical input hash',
        quantile_crossing_fraction=float((np.diff(quantiles, axis=1) < 0).mean()))
