"""Pinned Chronos-2 inference with complete cross-product contexts."""
from pathlib import Path
import time
import numpy as np
from .metrics import q50


def load_pipeline(cfg,device=None):
    import os
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF",cfg.get("cuda_allocator","expandable_segments:True"))
    import torch
    from chronos import Chronos2Pipeline
    from huggingface_hub import snapshot_download
    selected=device or cfg["device"]
    if selected.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: no automatic CPU substitution. Run the GPU diagnostics first.")
    path=snapshot_download(cfg["model_id"],revision=cfg["model_revision"],cache_dir=cfg["model_cache"],
                           allow_patterns=["*.json","*.safetensors","README.md"])
    dtype=torch.float32 if selected=="cpu" else getattr(torch,cfg["dtype"])
    pipe=Chronos2Pipeline.from_pretrained(path,device_map=selected,dtype=dtype,
                                         attn_implementation=cfg["attention_implementation"])
    pipe.model.eval()
    for p in pipe.model.parameters():
        p.requires_grad_(False)
    return pipe,path


def forecast(pipe,history,groups,cfg,out=None,progress=None):
    """Every group is atomic: full joint context, never independently sharded.

    Singleton groups may share a compute batch; their attention groups remain
    separate. For larger groups a single [members, history] target is passed.
    """
    import torch
    from .chronos_attention import install_query_blocking
    install_query_blocking(pipe.model,cfg["query_chunk"],cfg["feedforward_chunk"])
    if np.any(groups<0) or len(groups)!=len(history):
        raise ValueError("Invalid group assignments")
    levels=np.array(pipe.quantiles,dtype=float)
    n=len(history)
    quantiles=np.empty((n,len(levels),cfg["horizon"]),dtype=np.float32)
    seen=np.zeros(n,dtype=np.uint8)
    members=[np.flatnonzero(groups==g) for g in np.unique(groups)]
    singleton=[idx for idx in members if len(idx)==1]
    joint=[idx for idx in members if len(idx)>1]
    calls=0
    start=time.monotonic()
    for s in range(0,len(singleton),cfg["individual_batch_size"]):
        idx=np.concatenate(singleton[s:s+cfg["individual_batch_size"]])
        # A list of 1-D arrays yields distinct attention group IDs.
        pred=pipe.predict([history[i] for i in idx],prediction_length=cfg["horizon"],
            batch_size=len(idx),context_length=history.shape[1],cross_learning=False)
        quantiles[idx]=np.concatenate([p.cpu().float().numpy() for p in pred],axis=0)
        seen[idx]+=1
        calls+=1
    for j,idx in enumerate(joint):
        # Exactly one task containing every member. cross_learning=True is explicit;
        # a multi-target input already shares one group even with its default False.
        pred=pipe.predict([{"target":history[idx]}],prediction_length=cfg["horizon"],
            batch_size=len(idx),context_length=history.shape[1],cross_learning=True)[0]
        quantiles[idx]=pred.cpu().float().numpy()
        seen[idx]+=1
        calls+=1
        if progress is not None and (j%25==0 or j==len(joint)-1):
            progress(f"joint groups {j+1}/{len(joint)}, members={len(idx)}, elapsed={time.monotonic()-start:.1f}s")
    assert (seen==1).all()
    assert np.isfinite(quantiles).all()
    point=q50(quantiles,levels)
    if out is not None:
        np.savez_compressed(Path(out)/"quantiles.npz",quantiles=quantiles,levels=levels)
    return point,dict(groups=len(members),max_context_products=max(map(len,members)),
        context_products_mean=float(np.mean([len(idx) for idx in members])),
        covered_skus=int(seen.sum()),calls=calls,seconds=time.monotonic()-start,
        quantile_crossing_fraction=float((np.diff(quantiles,axis=1)<0).mean()))
