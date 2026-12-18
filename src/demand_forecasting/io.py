"""Artifact integrity and atomic output helpers."""
import hashlib,json
from pathlib import Path
import numpy as np
def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""):
            h.update(b)
    return h.hexdigest()

def atomic_json(path,obj):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,default=str))
    tmp.replace(path)

def aggregate(values,family):
    out=np.zeros((int(family.max())+1,values.shape[1]),dtype=np.float64)
    np.add.at(out,family,values)
    return out

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

def atomic_npy(path, a):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.save(f, a)
    tmp.replace(path)

def validate_prediction(p, n, horizon=4):
    p = np.asarray(p, dtype=np.float64)
    if p.shape != (n, horizon) or not np.isfinite(p).all() or np.any(p < 0):
        raise ValueError(f"Invalid q50: {p.shape}, expected {(n, horizon)}")
    return p
