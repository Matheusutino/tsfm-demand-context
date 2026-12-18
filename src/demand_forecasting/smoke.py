"""Real-data inference check; never presented as full-cohort forecast accuracy."""
from pathlib import Path
import json
import time

import numpy as np

from .experiment import ROOT, Study
from .io import atomic_json, sha
from .model import forecast, load_pipeline


def run_smoke(dataset="historicas", backend="chronos2", output=None):
    import torch

    root = Path(output) if output else ROOT/"results/smoke/v10"/backend/dataset
    root.mkdir(parents=True, exist_ok=True)
    study = Study(dataset, root, backend=backend)
    marker = root/"complete.json"
    if marker.exists():
        audit = json.loads(marker.read_text())
        if (audit['dataset'] != dataset or audit['backend'] != backend or
                audit['config'] != study.cfg or audit['processed_input_hashes'] != study.data.manifest['sha256']):
            raise ValueError('Completed smoke configuration changed; use a new output directory')
        for name, expected in audit['artifacts'].items():
            if sha(root/name/'q50.npy') != expected:
                raise ValueError('Completed smoke artifact changed')
        print(f'Reused verified {backend} smoke: {marker}')
        return audit
    cutoff = study.cuts["validation"][0]
    labels = study.labels(cutoff, 11, study.ks[0])
    candidates = [g for g in np.unique(labels)
                  if (labels == g).sum() > 32 and study.members(cutoff)[labels == g].all() and np.nansum(study.y[labels == g, :cutoff]) > 0]
    if not candidates:
        raise ValueError("No nonempty real cluster above 32 products for the joint-context check")
    group = min(candidates, key=lambda g: (labels == g).sum())
    idx = np.flatnonzero(labels == group)
    prepared_history = study.history(cutoff)
    history = prepared_history[idx].astype(np.float32)
    extra = int(np.flatnonzero(labels != group)[0])
    pipe, path = load_pipeline(study.cfg)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    results, diagnostics = {}, {}
    cases = {
        "joint": (history, np.zeros(len(idx), dtype=int)),
        "individual": (history, np.arange(len(idx))),
        "isolated_extra_task": (
            np.vstack([history, prepared_history[extra]]).astype(np.float32),
            np.r_[np.zeros(len(idx), dtype=int), 1],
        ),
    }
    for name, (past, groups) in cases.items():
        folder = root/name
        folder.mkdir(exist_ok=True)
        results[name], diagnostics[name] = forecast(pipe, past, groups, study.cfg, folder)
        np.save(folder/"q50.npy", results[name])
    torch.cuda.synchronize()
    np.testing.assert_allclose(results["joint"], results["isolated_extra_task"][:-1], rtol=1e-5, atol=1e-5)
    delta = np.abs(results["joint"]-results["individual"])
    if not (delta > 1e-5).any():
        raise AssertionError('Joint forecasts did not respond to cross-product context')
    audit = dict(
        dataset=dataset, backend=backend, purpose="real-data smoke, no forecast-accuracy evaluation",
        cutoff=cutoff, history_last_index=cutoff-1, products=len(idx), cluster_seed=11,
        complete_cluster=True, group_id=int(group), independent_sharding=False,
        covered_source_rows=idx.tolist(), model_path=str(path), config=study.cfg,
        processed_input_hashes=study.data.manifest["sha256"],
        joint_vs_individual_max_abs_diff=float(delta.max()),
        joint_vs_individual_changed_product_share=float((delta.max(axis=1) > 1e-5).mean()),
        separate_task_isolation_passed=True,
        wall_seconds=time.monotonic()-start,
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
        diagnostics=diagnostics,
        artifacts={name: sha(root/name/"q50.npy") for name in cases},
    )
    atomic_json(root/"complete.json", audit)
    print(f"Verified {backend} on {len(idx)} real products in one complete joint cluster: {root/'complete.json'}")
    return audit
